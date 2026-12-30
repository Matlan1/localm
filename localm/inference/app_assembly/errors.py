# SPDX-License-Identifier: AGPL-3.0-or-later
"""The exception handlers ``create_app()`` installs: a generic, logged 500 for
anything unhandled, a debug-log seam in front of FastAPI's own HTTPException
handler, a 422 formatter that stays serializable and bounded for any body, and
a 503 for a settings read that is too slow (with the middleware that answers it
when a middleware raised it)."""

from __future__ import annotations

import re
import threading
import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse

SERVER_ERROR_LOG_INTERVAL_S = 30.0
# Control characters (CR/LF included), DEL, C1 and the Unicode line separators.
_ONE_LINE_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")


def error_body(path: str, status: int, detail) -> dict:
    """The JSON body of an error answer for a request to *path*: ``{"detail":
    detail}``, plus the error field the clients of *path*'s protocol read. An
    Ollama route (the Ollama paths, ``/api/blobs/...`` and the Ollama management
    paths) adds ``"error": "<message>"``; ``/v1/messages...`` adds Anthropic's
    ``"type": "error"`` and ``"error": {"type", "message"}``; every other
    ``/v1/...`` path adds OpenAI's ``"error": {"message", "type", "param",
    "code"}`` (:func:`responses_protocol.error_body`). Any other path gets
    ``{"detail": detail}`` alone."""
    from localm.inference import anthropic_protocol as A
    from localm.inference import ollama_protocol as O
    from localm.inference import responses_protocol as R
    body: dict = {"detail": detail}
    message = detail if isinstance(detail, str) else str(detail)
    if (path in O.INFERENCE_POST_PATHS or path in O.READ_GET_PATHS
            or path in (O.SHOW_PATH, O.COPY_PATH) or path in O.MANAGEMENT_PATHS
            or path.startswith(O.BLOBS_PREFIX)):
        body["error"] = message
    elif path == "/v1/messages" or path.startswith("/v1/messages/"):
        body.update(A.error_body(status, message))
    elif path.startswith("/v1/"):
        body.update(R.error_body(status, message))
    return body


def read_slow_response(method: str, path: str, exc) -> JSONResponse:  # noqa: ANN001
    """The 503 for a ``config.ConfigReadSlow`` *exc* raised while answering
    *method* *path*, with its Retry-After. Logs one debug-mode line."""
    from localm.debuglog import logger as _dbg
    _dbg.info("%s %s refused: %s", method, _ONE_LINE_RE.sub(" ", path), exc)
    return JSONResponse(
        status_code=503,
        content=error_body(path, 503, "localm's settings are not readable right now: "
                           f"reading {_ONE_LINE_RE.sub(' ', str(exc.name))} is "
                           "taking too long (a busy disk?). Nothing was read; "
                           "try again in a moment."),
        headers={"Retry-After": str(exc.retry_after_s)})


class ConfigReadSlowAnswer:
    """ASGI middleware that answers a request with :func:`read_slow_response`
    when ``config.ConfigReadSlow`` escapes everything inside it (a route or a
    middleware) before the response has started. Raised after the response
    started, the exception propagates unchanged."""

    def __init__(self, app) -> None:  # noqa: ANN001
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from localm.config import ConfigReadSlow
        started = False

        async def _send(message) -> None:  # noqa: ANN001
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, _send)
        except ConfigReadSlow as exc:
            if started:
                raise
            response = read_slow_response(scope.get("method", ""), scope.get("path", ""), exc)
            await response(scope, receive, send)


def add_config_read_slow_answer(app: FastAPI) -> None:
    """Add :class:`ConfigReadSlowAnswer`. ``create_app()`` adds it after every
    middleware that can read the settings, so it wraps them all."""
    app.add_middleware(ConfigReadSlowAnswer)


def register_exception_handlers(app: FastAPI) -> None:
    """Install the nine handlers. The response of each is pinned by
    tests/test_create_app_characterization.py, the load-busy 503 by
    tests/test_load_lease.py, and the slow-read 503 by
    tests/test_config_reads_off_the_loop.py."""
    from localm.config import ConfigLockTimeout, ConfigReadSlow
    from localm.inference.backends.base import ChosenCardMissingError
    from localm.inference.load_lease import LoadBusyError
    from localm.memory import FactTooLong
    from localm.storekit import StoreFileBusy

    @app.exception_handler(ConfigReadSlow)
    async def _config_read_slow(request, exc):  # noqa: ANN001 - framework signature
        return read_slow_response(request.method, request.url.path, exc)

    @app.exception_handler(ChosenCardMissingError)
    async def _chosen_card_missing(request, exc):  # noqa: ANN001 - framework signature
        from localm import livefeed
        livefeed.kick("load notice")
        return JSONResponse(status_code=409, content=error_body(request.url.path, 409, str(exc)))

    @app.exception_handler(LoadBusyError)
    async def _load_busy(request, exc):  # noqa: ANN001 - framework signature
        from localm.debuglog import logger as _dbg
        _dbg.info("%s %s refused: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=503,
            content=error_body(request.url.path, 503, str(exc)),
            headers={"Retry-After": str(exc.retry_after_s)})

    @app.exception_handler(ConfigLockTimeout)
    async def _config_busy(request, exc):  # noqa: ANN001 - framework signature
        from localm.debuglog import logger as _dbg
        _dbg.warning("%s %s not saved: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=503,
            content=error_body(request.url.path, 503,
                               "localm's settings are busy: another localm "
                               "process is writing them. Nothing was saved; "
                               "try again in a moment."),
            headers={"Retry-After": "5"})

    @app.exception_handler(StoreFileBusy)
    async def _store_file_busy(request, exc):  # noqa: ANN001 - framework signature
        from localm.debuglog import logger as _dbg
        _dbg.warning("%s %s not saved: %s", request.method, request.url.path, exc.strerror)
        return JSONResponse(
            status_code=503,
            content=error_body(request.url.path, 503, exc.strerror),
            headers={"Retry-After": "5"})

    @app.exception_handler(FactTooLong)
    async def _fact_too_long(request, exc):  # noqa: ANN001 - framework signature
        return JSONResponse(status_code=413, content={
            **error_body(request.url.path, 413, f"Not saved: {exc}"),
            "too_long": {"chars": exc.chars, "limit": exc.limit, "begins": exc.begins}})

    # One backstop so an unexpected error in ANY route returns a consistent
    # JSON 500 and is logged, instead of leaking a traceback or bare body. This
    # standardises the response shape and logging so a failing request is a clean
    # 500, never a crash or info leak. (A native fault - a C-extension segfault -
    # cannot be caught in-process; those are prevented at the source, e.g. voice
    # audio is validated before the native path, and surfaced via the crash marker.)
    @app.exception_handler(Exception)
    async def _unhandled_error(request, exc):  # noqa: ANN001 - framework signature
        # A ConfigReadSlow raised by a middleware reaches this handler, not the
        # one registered for its class.
        if isinstance(exc, ConfigReadSlow):
            return read_slow_response(request.method, request.url.path, exc)
        from localm.debuglog import logger as _dbg
        _dbg.exception("unhandled error: %s %s", request.method, request.url.path)
        detail = "Internal server error"
        if isinstance(exc, OSError) and exc.strerror and exc.filename is not None:
            detail = f"Internal server error: {exc.strerror}"
        return JSONResponse(status_code=500,
                            content=error_body(request.url.path, 500, detail))

    # A refusal carries its REASON in the HTTPException detail, and that detail
    # is logged next to the status so a refusal is self-diagnosing from the debug
    # log alone rather than leaving only a status and a timing.
    #
    # Gated on debug_enabled() like the request/timing lines it sits beside, NOT
    # on debug_content_enabled(): an HTTPException detail is server-authored
    # operational text (which validation refused, which capability is missing),
    # never chat content. Nothing here reads the request body. See
    # docs/privacy.md and the same debug_enabled() gate on the request log
    # (app_assembly/diagnostics.py).
    #
    # Registered for starlette's HTTPException (fastapi's subclasses it, and
    # fastapi registers the starlette class as its own key), then DELEGATED to
    # fastapi's own handler so the response - status, body shape, and any
    # WWW-Authenticate / Retry-After headers - stays byte-identical. This is a
    # logging seam, not a response change.
    from starlette.exceptions import HTTPException as _StarletteHTTPException

    # A 5xx refusal other than 503 is logged at WARNING in every mode, at most
    # once per (method, path, status) per SERVER_ERROR_LOG_INTERVAL_S; the next
    # line for that key counts the ones held back. A 4xx and a 503 (not
    # available right now, e.g. /health with no model) stay debug-mode DEBUG lines.
    _5xx_lock = threading.Lock()
    _5xx_seen: dict = {}

    def _server_error_due(key) -> int:
        """-1 when a 5xx line for *key* is held back, else the number of lines
        held back since the last one logged."""
        now = time.monotonic()
        with _5xx_lock:
            last, held = _5xx_seen.get(key, (None, 0))
            if last is not None and now - last < SERVER_ERROR_LOG_INTERVAL_S:
                _5xx_seen[key] = (last, held + 1)
                return -1
            if len(_5xx_seen) >= 512 and key not in _5xx_seen:
                _5xx_seen.pop(next(iter(_5xx_seen)))
            _5xx_seen[key] = (now, 0)
            return held

    @app.exception_handler(_StarletteHTTPException)
    async def _log_http_exception(request, exc):  # noqa: ANN001 - framework signature
        from fastapi.exception_handlers import http_exception_handler
        from localm.debuglog import debug_enabled, logger as _dbg
        from localm.inference.errors import (UNDECODABLE_BODY_MESSAGE,
                                             is_undecodable_body)
        undecodable = is_undecodable_body(exc)
        status = 422 if undecodable else exc.status_code
        server_error = status >= 500 and status != 503
        if server_error or debug_enabled():
            # Truncated: a detail can be long by design (the VRAM-overflow 503
            # carries a multi-line "Options:" list), and the point here is to
            # name the cause, not to mirror the whole body into the log.
            detail = (UNDECODABLE_BODY_MESSAGE if undecodable
                      else str(getattr(exc, "detail", "") or ""))
            if len(detail) > 500:
                detail = detail[:500] + " ...[truncated]"
            if not server_error:
                _dbg.debug("%s %s refused %d: %s", request.method,
                           request.url.path, status, detail)
            else:
                path = _ONE_LINE_RE.sub(" ", request.url.path)
                held = _server_error_due((request.method, path, status))
                if held >= 0:
                    _dbg.warning("%s %s failed %d: %s%s", request.method,
                                 path, status,
                                 _ONE_LINE_RE.sub(" ", detail),
                                 f" ({held} more like this not logged)" if held else "")
        if undecodable:
            return JSONResponse(status_code=422,
                                content={**error_body(request.url.path, 422,
                                                      UNDECODABLE_BODY_MESSAGE),
                                         "errors": []})
        body = error_body(request.url.path, exc.status_code, exc.detail)
        if len(body) == 1:
            return await http_exception_handler(request, exc)
        return JSONResponse(status_code=exc.status_code, content=body,
                            headers=getattr(exc, "headers", None))

    from fastapi.exceptions import RequestValidationError

    from localm.inference.errors import json_invalid_text

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request, exc):  # noqa: ANN001 - framework signature
        # A 422 body must stay serializable. pydantic records the offending value
        # under `input`; when a client sends a NON-FINITE number (NaN / Infinity),
        # Starlette's JSONResponse serializes the error with allow_nan=False and
        # CRASHES into a 500 - so a bad numeric param turned a clean 422 into an
        # unhandled 500 (live-confirmed: `top_k: NaN`, `seed: NaN`, and any float
        # field once allow_inf_nan=False rejects it). Replace non-finite floats in
        # the error detail so the 422 always renders. Same shape as FastAPI's
        # default handler for every other (finite) validation error.
        # The 422 body must also stay BOUNDED. pydantic records the offending
        # value under `input` verbatim, so a deeply-nested body puts that nesting
        # in the error object - and `jsonable_encoder` walks it recursively. A
        # ~2 KB body of `[[[[...]]]]` therefore raised RecursionError INSIDE this
        # handler, so FastAPI could not build a response at all and the documented
        # 422 became an opaque 500. Measured: a window around 961 to ~2900 levels
        # (shallower parses and validates cleanly; deeper is refused by the JSON
        # parser's own depth limit first), ~0.25 s of event-loop CPU per request,
        # and a 147x latency rise on unrelated requests under four connections.
        # Same failure the NaN note above describes, by a different route.
        import math

        from fastapi.encoders import jsonable_encoder

        _MAX_ERR_DEPTH = 20     # far past anything a real API request nests
        _MAX_INPUT_BYTES = 200
        _ELIDED = "...[nested value elided]"

        def _depth_capped(v, depth: int = 0):
            """Prune the error object BEFORE `jsonable_encoder` ever sees it.

            The ORDER is the fix. Pruning afterwards cannot work, because the
            encoder is what recurses: it would blow the stack before any depth
            limit downstream of it got the chance to apply."""
            if depth >= _MAX_ERR_DEPTH:
                return _ELIDED
            if isinstance(v, (bytes, bytearray)):
                # Raw (non-JSON) body bytes: shown as bounded text, never decoded strictly.
                return bytes(v[:_MAX_INPUT_BYTES]).decode("utf-8", "replace")
            if isinstance(v, dict):
                return {k: _depth_capped(x, depth + 1) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_depth_capped(x, depth + 1) for x in v]
            return v

        def _finite_safe(v, depth: int = 0):
            if depth >= _MAX_ERR_DEPTH:
                return _ELIDED
            if isinstance(v, float) and not math.isfinite(v):
                return repr(v)      # "nan" / "inf" / "-inf"
            if isinstance(v, dict):
                return {k: _finite_safe(x, depth + 1) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_finite_safe(x, depth + 1) for x in v]
            return v

        # _finite_safe runs AFTER the encoder: the encoder itself can PRODUCE a
        # non-finite float (a Decimal("NaN") becomes float("nan")), so running it
        # before would let a NaN reach the response and 500. Only the DEPTH prune
        # runs ahead of the encoder.
        try:
            safe = _finite_safe(jsonable_encoder(_depth_capped(exc.errors())))
        except RecursionError:
            # SAFETY NET, not the fix: it catches a shape the prune above cannot
            # reach (a deeply nested object that is not a dict/list/tuple, which
            # passes through untouched and the encoder then recurses into). The
            # prune stays: this catch still pays the full CPU cost of the
            # recursion. Warned rather than silenced, since reaching it means a
            # shape got past the prune.
            from localm.debuglog import logger as _dbg
            _dbg.warning("validation error for %s was too deeply nested to "
                         "encode even after depth-capping; returned a 422 "
                         "without the structured detail", request.url.path)
            safe = []

        def _field(err) -> str:
            # Drop the "body"/"query" container so the user sees the name they
            # actually typed ("max_tokens"), not pydantic's full path.
            parts = [str(p) for p in (err.get("loc") or ())
                     if p not in ("body", "query", "path", "header")]
            return ".".join(parts) or "request"

        def _one(err) -> str:
            if err.get("type") == "json_invalid":
                return json_invalid_text(err)
            name = _field(err)
            msg = (err.get("msg") or "is invalid").strip()
            # pydantic phrases these as "Input should be X", which reads as
            # "max_tokens input should be X" once the field name is prepended.
            # "max_tokens must be X" is the same information, in English.
            if msg.lower().startswith("input should be "):
                msg = "must be " + msg[len("input should be "):]
            elif msg[:1].isupper():
                msg = msg[0].lower() + msg[1:]
            # On a MISSING field pydantic reports the whole request body as
            # `input`, so echoing it back is noise, not evidence.
            got = ("" if err.get("type") == "missing" or "input" not in err
                   else f" (got {err.get('input')!r})")
            return f"{name} {msg}{got}"

        # `detail` is the human sentence, because every client in this repo does
        # `data.detail || r.statusText` and stringifying pydantic's error LIST
        # there is what produced the unreadable dump users were shown. The
        # structured form is preserved verbatim under `errors` for anything that
        # wants to parse it - nothing is lost, it just stops being the thing a
        # person reads.
        try:
            summary = "; ".join(_one(e) for e in (safe or []))
        except Exception:   # never let error FORMATTING turn a 422 into a 500
            summary = ""
        return JSONResponse(
            status_code=422,
            content={**error_body(request.url.path, 422,
                                  summary or "Request validation failed"),
                     "errors": safe})
