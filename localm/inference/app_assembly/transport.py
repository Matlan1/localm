# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pure-ASGI transport middleware. Three are added after every
BaseHTTPMiddleware handler so they wrap them all: the request-body cap, the
disconnect signal and, outermost, the hang alarm's in-flight bookkeeping. Four
are added before every other middleware, so they are the innermost: the
registration of typed text, the request privacy scope, the client-left answer
around it, and the credential recheck of streaming responses around them."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qsl

from fastapi import FastAPI

import localm.inference.http_server as _hs
from localm import typedtext


class ClientLeftMiddleware:
    """Answer 499 with an empty body for a request whose handler raised
    ``asyncio.CancelledError`` itself, before sending any response, after the
    client disconnected (the poll ``_DisconnectSignalMiddleware`` publishes says
    so). Logs one DEBUG line for it.

    Re-raised unchanged: a cancellation delivered to the task (server shutdown,
    a cancel scope), one raised after a response started, one while the client
    is still connected, and one on a request with no disconnect poll."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def _send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, _send)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if started or task is None or task.cancelling():
                raise
            poll = scope.get(_hs._DISCONNECT_POLL_KEY)
            if poll is None or not await poll():
                raise
            from localm.debuglog import logger as _dbg
            _dbg.debug("%s %s: the client left before the response; answered 499",
                       scope.get("method"), scope.get("path"))
            await send({"type": "http.response.start", "status": 499,
                        "headers": [(b"content-length", b"0")]})
            await send({"type": "http.response.body", "body": b""})


#: Seconds between two checks of a streaming response's credential while no
#: credential changed in this process.
CREDENTIAL_RECHECK_S = 5.0


class _CredentialGone(Exception):
    """Raised through a streaming response's send when its credential is no
    longer accepted."""


class CredentialRecheckMiddleware:
    """End a streaming response whose request presented a key or a session
    cookie once that credential is no longer accepted (revoked, expired,
    cleared, replaced) or lost a right it had when the request was admitted
    (``http_server.lost_a_right``). Sets ``auth.REQUEST_RECORD`` for every request.

    Before each body chunk, the credential is checked again with the
    request-start check (``http_server._require_auth``) when
    :func:`localm.auth.revocation_epoch` moved since the request started or
    was last checked, or :data:`CREDENTIAL_RECHECK_S` seconds passed. When it is refused, the
    response is closed with an empty final chunk and the send raises, which ends
    the response the way a client disconnect ends it: a
    :class:`localm.streaming_response.StreamingResponse` then closes its body
    iterator, so the generation behind the stream is stopped. A response that presented no
    credential, or whose first body chunk came while no key was configured and
    ``require_auth`` was off (open mode, where the GUI's shell token is not a
    key), is not checked.
    Whether to check is decided once, off the event loop, at the first body
    chunk that has more to follow; a response sent in one chunk never asks."""

    def __init__(self, app) -> None:
        self.app = app

    @staticmethod
    def _has_credential(scope) -> bool:
        from starlette.requests import Request

        from localm import auth
        token, _source = _hs._request_token(Request(scope))
        return bool(token and token.strip()) and (
            auth.any_key_configured() or auth.require_auth_enabled())

    @staticmethod
    def _accepted(scope) -> bool:
        from fastapi import HTTPException
        from starlette.requests import Request

        request = Request(scope)
        again = _hs.look_only(request)
        try:
            _hs._require_auth(again)
        except HTTPException:
            return False
        return not _hs.lost_a_right(request, again)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from fastapi.concurrency import run_in_threadpool

        from localm import auth
        loop = asyncio.get_running_loop()
        state = {"epoch": auth.revocation_epoch(), "at": loop.time(),
                 "gone": False, "checked_cred": None}

        async def _send(message):
            if state["gone"]:
                raise _CredentialGone()
            if (message["type"] == "http.response.body" and message.get("more_body")
                    and state["checked_cred"] is None):
                state["checked_cred"] = await run_in_threadpool(
                    self._has_credential, scope)
            if (message["type"] == "http.response.body" and message.get("more_body")
                    and state["checked_cred"]):
                epoch = auth.revocation_epoch()
                if (epoch != state["epoch"]
                        or loop.time() - state["at"] >= CREDENTIAL_RECHECK_S):
                    state["epoch"], state["at"] = epoch, loop.time()
                    if not await run_in_threadpool(self._accepted, scope):
                        state["gone"] = True
                        from localm.debuglog import logger as _dbg
                        _dbg.info("%s %s: the credential of this stream is no longer "
                                  "accepted; the stream was ended",
                                  scope.get("method"), scope.get("path"))
                        await send({"type": "http.response.body", "body": b"",
                                    "more_body": False})
                        raise _CredentialGone()
            await send(message)

        from starlette.requests import Request
        kept = auth.REQUEST_RECORD.set(_hs._caller_record(Request(scope)))
        try:
            await self.app(scope, receive, _send)
        except BaseException as e:
            if not state["gone"] or not _only_credential_gone(e):
                raise
        finally:
            auth.REQUEST_RECORD.reset(kept)


def _only_credential_gone(e: BaseException) -> bool:
    """True when *e* is :class:`_CredentialGone`, or an exception group (any
    depth) holding nothing else."""
    if isinstance(e, _CredentialGone):
        return True
    inner = getattr(e, "exceptions", None)
    return bool(inner) and all(_only_credential_gone(x) for x in inner)


def add_credential_recheck(app: FastAPI) -> None:
    """Add :class:`CredentialRecheckMiddleware`. Call before any
    BaseHTTPMiddleware handler is added, so it wraps the route's own send."""
    app.add_middleware(CredentialRecheckMiddleware)


class RequestPrivacyMiddleware:
    """Run a request whose session mode is privacy while the server's is not
    (``http_server.request_session_mode``: an owner caller's
    ``X-Localm-Session-Mode``, or its ``X-Client-Id`` surface) inside
    ``audit.request_privacy``, from the route handler to the last byte of the
    response. A mode that cannot be resolved counts as privacy and is logged
    as a warning. The mode is resolved off the event loop, and only for a
    request that sends ``X-Localm-Session-Mode`` or names the chat or coder
    surface in ``X-Client-Id``; any other request has the server's mode. A chat of
    the owner whose own mode keeps it is marked as such (*chat_kept*)."""

    def __init__(self, app) -> None:
        self.app = app

    @staticmethod
    def _may_narrow(scope) -> bool:
        from localm.audit import CLIENT_ID_HEADER, SESSION_MODE_HEADER, _CALLER_SURFACES
        mode_name = SESSION_MODE_HEADER.lower().encode()
        client_name = CLIENT_ID_HEADER.lower().encode()
        for name, value in scope.get("headers") or ():
            if name == mode_name:
                return True
            if name == client_name and (
                    value.decode("latin-1").strip().lower() in _CALLER_SURFACES):
                return True
        return False

    @staticmethod
    def _is_privacy(scope) -> bool:
        from localm.audit import SessionMode
        try:
            from starlette.requests import Request
            return _hs.request_session_mode(_hs.look_only(Request(scope))) == SessionMode.PRIVACY
        except Exception as e:   # noqa: BLE001
            from localm.debuglog import logger as _dbg
            _dbg.warning("could not resolve the session mode of a request (%s: %s); "
                         "treating it as privacy mode", type(e).__name__, e)
            return True

    @staticmethod
    def _chat_is_kept(scope) -> bool:
        from localm.audit import caller_is_recorded
        from starlette.requests import Request
        try:
            client, asserted = _hs._owner_caller_headers(_hs.look_only(Request(scope)))
        except Exception as e:   # noqa: BLE001
            from localm.debuglog import logger as _dbg
            _dbg.warning("could not resolve the caller of a request (%s: %s); its chat "
                         "counts as not kept", type(e).__name__, e)
            return False
        return (client or "").strip().lower() == "chat" and caller_is_recorded(client, asserted)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from fastapi.concurrency import run_in_threadpool
        from localm.audit import request_privacy
        private = (self._may_narrow(scope)
                   and await run_in_threadpool(self._is_privacy, scope))
        kept = private and await run_in_threadpool(self._chat_is_kept, scope)
        with request_privacy(private, chat_kept=kept):
            await self.app(scope, receive, send)


class CoderRequestMiddleware:
    """Run a request from the coder (an owner caller whose ``X-Client-Id`` is
    ``coder``, see ``http_server._owner_caller_headers``) inside
    ``backends.base.no_stall_limits``, from the route handler to the last byte
    of the response: a slow model never ends its reply. The caller is resolved
    off the event loop, and only for a request that names the coder in
    ``X-Client-Id``."""

    def __init__(self, app) -> None:
        self.app = app

    @staticmethod
    def _names_coder(scope) -> bool:
        from localm.audit import CLIENT_ID_HEADER
        client_name = CLIENT_ID_HEADER.lower().encode()
        return any(name == client_name and value.decode("latin-1").strip() == "coder"
                   for name, value in scope.get("headers") or ())

    @staticmethod
    def _is_coder(scope) -> bool:
        from starlette.requests import Request
        return _hs._owner_caller_headers(_hs.look_only(Request(scope)))[0] == "coder"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self._names_coder(scope):
            await self.app(scope, receive, send)
            return
        from fastapi.concurrency import run_in_threadpool

        from localm.inference.backends.base import no_stall_limits
        if not await run_in_threadpool(self._is_coder, scope):
            await self.app(scope, receive, send)
            return
        with no_stall_limits():
            await self.app(scope, receive, send)


# Path parts of the routes whose fields name a model or a file of one.
_NAMING_ROUTES = ("/discover", "/models", "/lora")
# Path parts of the routes that take a report or a technical error as it is.
_UNREGISTERED_ROUTES = ("bug-report", "feedback", "gui-error")
# A body this large is read for typed text off the event loop.
_OFF_LOOP_BODY_BYTES = 64_000


class TypedTextMiddleware:
    """Register the typed text of a request (``typedtext.HANDED_FIELDS`` of a
    JSON body and of the query, and a job's name) before its route handler
    reads it, and keep what names a model or a file. On a route that finds or
    manages models every value is such a name. A bug report's and feedback's
    own text and an error the GUI sends to the log are not registered."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "") if scope["type"] == "http" else ""
        if not path or any(part in path for part in _UNREGISTERED_ROUTES):
            await self.app(scope, receive, send)
            return
        naming = any(part in path for part in _NAMING_ROUTES)
        fields = typedtext.HANDED_FIELDS | ({"name"} if "/jobs" in path else set())

        def register(value) -> None:
            if naming:
                typedtext.keep_all(value)
            else:
                typedtext.hand_fields(value, fields)

        for key, value in parse_qsl(scope.get("query_string", b"").decode("latin-1")):
            register({key: value})
        headers = dict(scope.get("headers") or ())
        kind = headers.get(b"content-type", b"")
        # A JSON body may also arrive unlabelled, or as curl labels its -d data.
        if not kind.startswith((b"application/json", b"application/x-www-form-urlencoded")) and kind:
            await self.app(scope, receive, send)
            return
        body = bytearray()

        async def _receive():
            message = await receive()
            if message["type"] == "http.request":
                body.extend(message.get("body", b""))
                if not message.get("more_body"):
                    try:
                        if len(body) > _OFF_LOOP_BODY_BYTES:
                            from fastapi.concurrency import run_in_threadpool
                            await run_in_threadpool(register, json.loads(body))
                        else:
                            register(json.loads(body))
                    except (ValueError, RecursionError):
                        pass   # not JSON or nested too deeply: the route refuses it
                    body.clear()
            return message

        await self.app(scope, _receive, send)


def add_typed_text(app: FastAPI) -> None:
    """Add :class:`TypedTextMiddleware`."""
    app.add_middleware(TypedTextMiddleware)


def add_coder_requests(app: FastAPI) -> None:
    """Add :class:`CoderRequestMiddleware`. Call before any other middleware
    is added, so it runs in the task that runs the route handler and sends the
    response body."""
    app.add_middleware(CoderRequestMiddleware)


def add_request_privacy(app: FastAPI) -> None:
    """Add :class:`RequestPrivacyMiddleware`. Call before any other middleware
    is added, so it runs in the task that runs the route handler and sends the
    response body."""
    app.add_middleware(RequestPrivacyMiddleware)


def add_client_left_answer(app: FastAPI) -> None:
    """Add :class:`ClientLeftMiddleware`. Call before any other middleware is
    added, except :func:`add_request_privacy`: it must sit inside every
    BaseHTTPMiddleware handler, which turns a
    handler's CancelledError into ``RuntimeError("No response returned.")``."""
    app.add_middleware(ClientLeftMiddleware)


def add_transport_middleware(app: FastAPI) -> None:
    """Add the three, innermost first."""
    # Outside every BaseHTTPMiddleware handler added before it (none of which touch the
    # body), so it sees the raw ASGI receive() for its body-size accounting. The
    # _DisconnectSignalMiddleware added right after passes receive() through
    # untouched, so this still gets the raw stream.
    app.add_middleware(_hs._BodyStreamCapMiddleware)
    # Added LAST (== outermost) so its disconnect poll is bound to the raw receive,
    # OUTSIDE the BaseHTTPMiddleware handlers that otherwise mask http.disconnect
    # from the non-streaming inference path (see the class + _generate_full).
    app.add_middleware(_hs._DisconnectSignalMiddleware)
    # Outermost of the three: in-flight/progress bookkeeping for the hang
    # alarm's starvation detector. Pure ASGI and content-free (counts and
    # clocks only); sits outside every layer that can hold a request, so a
    # request wedged in ANY inner layer still shows as in flight. Only the
    # metrics counter and the debug request log, both pass-through, wrap it.
    from localm.inference._hang_alarm import RequestProgressMiddleware
    app.add_middleware(RequestProgressMiddleware)
