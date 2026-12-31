# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ollama-native routes: /api/tags, /api/ps, /api/show, /api/version,
/api/chat, /api/generate, /api/embed, /api/embeddings and /api/copy, plus
/api/pull, /api/push, /api/create, /api/delete and /api/blobs/{digest}, which
answer 501 with the localm equivalent.

Chat and generate translate the request to an OpenAI chat body and call the
registered /v1/chat/completions endpoint with a derived request, so capability
routing, peer routing, compaction, pins and audit behave exactly as on /v1.
Every route is an exact path on the same app and port; the wire translation
lives in ``localm.inference.ollama_protocol``."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

import localm
import localm.inference.http_server as _hs
from localm import peer_routing, scopes
from localm.executor import get_plugin_executor
from localm.inference import ollama_protocol as P
from localm.inference.errors import UNDECODABLE_BODY_MESSAGE, is_undecodable_body
from localm.inference.protocol import ChatRequest, CompletionRequest, EmbeddingRequest
from localm.streaming_response import StreamingResponse
from localm.inference.routes._chat_bridge import (
    EndpointMissing, chat_endpoint, collect_body, derived_request, validation_text,
)

_NDJSON = "application/x-ndjson"
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf")
_LISTED_MODEL_TYPES = ("llm", "embedding")


class OllamaRoute(APIRoute):
    """An APIRoute whose failures are rendered as ``{"error": "<message>"}``,
    the body Ollama clients read: a refused credential or scope, a request that
    fails validation (a 400, as in Ollama) and an :class:`OllamaError`. The
    wrapped handler covers everything FastAPI does for the route, dependencies
    and body validation included.

    A request with no ``Origin`` header whose body parses as a JSON object is
    read as JSON whatever its ``Content-Type`` says (``curl -d`` sends
    ``application/x-www-form-urlencoded``), as Ollama does. A request carrying
    ``Origin`` (any browser page) keeps FastAPI's strict content-type check, so
    a cross-origin page cannot send a JSON body without a CORS preflight. A body
    that is not a JSON object is left to FastAPI unchanged."""

    def get_route_handler(self):
        original = super().get_route_handler()
        takes_body = self.body_field is not None

        async def handler(request: Request) -> Response:
            if takes_body:
                await _read_untyped_json_as_json(request)
            try:
                return await original(request)
            except P.OllamaError as exc:
                return _error(exc.status, exc.message)
            except StarletteHTTPException as exc:
                if is_undecodable_body(exc):
                    return _error(400, UNDECODABLE_BODY_MESSAGE)
                detail = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail)
                return _error(exc.status_code, detail, exc.headers)
            except RequestValidationError as exc:
                return _error(400, validation_text(exc.errors()))
        return handler


_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_JSON_CONTENT_TYPE = (b"content-type", b"application/json")


def _is_json_media_type(value: bytes) -> bool:
    media = value.split(b";", 1)[0].strip().lower()
    return media == b"application/json" or (
        media.startswith(b"application/") and media.endswith(b"+json"))


async def _read_untyped_json_as_json(request: Request) -> None:
    """Relabel *request* as ``application/json`` when it has a body method, no
    ``Origin`` header, a ``Content-Type`` that is missing or not JSON, and a
    body that parses as a JSON object. Leaves every other request untouched.
    Reads (and so caches) the body; never raises for a bad body or a client
    that disconnects during the upload (FastAPI then answers it as before)."""
    if request.method not in _BODY_METHODS:
        return
    headers = request.scope.get("headers") or []
    content_type = None
    for name, value in headers:
        if name == b"origin":
            return
        if name == b"content-type":
            content_type = value
    if content_type is not None and _is_json_media_type(content_type):
        return
    try:
        body = await request.body()
    except ClientDisconnect:
        return
    if not body:
        return
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        return
    if not isinstance(parsed, dict):
        return
    request.scope["headers"] = [
        *(h for h in headers if h[0] != b"content-type"), _JSON_CONTENT_TYPE]


def _error(status: int, message: str,
           headers: Optional[Mapping[str, str]] = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message}, headers=headers)


def _endpoint(app: FastAPI, path: str):
    try:
        return chat_endpoint(app, path)
    except EndpointMissing as exc:
        raise P.OllamaError(500, str(exc)) from None


def _file_facts(entry: dict) -> tuple[int, Optional[float], str]:
    """``(size_bytes, mtime, format)`` of a registry entry's weights, read from
    disk. Blocking: run it in an executor."""
    from localm.model_manager.registry import _entry_path
    epath = _entry_path(entry)
    if epath is None:
        return 0, None, ""
    path = Path(epath)
    try:
        if path.is_file():
            st = path.stat()
            return st.st_size, st.st_mtime, path.suffix.lstrip(".").lower() or "unknown"
        if path.is_dir():
            weights = [f for f in path.iterdir()
                       if f.is_file() and f.suffix.lower() in _WEIGHT_SUFFIXES]
            size = sum(f.stat().st_size for f in weights)
            fmt = "safetensors" if any(f.suffix.lower() == ".safetensors"
                                       for f in weights) else "hf"
            return size, path.stat().st_mtime, fmt
    except OSError:
        pass
    return 0, None, ""


def _listed_models(registry: dict) -> dict[str, dict]:
    """Registry entries Ollama clients may see: chat and embedding models, plus
    the startup model when it is not registered."""
    out = {name: entry for name, entry in registry.items()
           if isinstance(entry, dict)
           and entry.get("model_type", "llm") in _LISTED_MODEL_TYPES}
    _hs.prune_removed_models(registry)
    default = _hs._default_model_name
    if default and default not in registry:
        startup = getattr(_hs._engine, "model_path", "")
        out[default] = {"path": str(startup) if startup else "", "source": "startup"}
    return out


# A parameter count in a model file or folder name, in billions or millions:
# "8B", "0.6B", "8x7B", "135M". A letter or digit right before it ("A3B", "E2B")
# is not one.
_PARAM_SIZE_RE = re.compile(r"(?i)(?<![a-z0-9.])((?:\d+x)?\d+(?:\.\d+)?)([bm])(?![a-z0-9])")


def _parameter_size(name: str) -> str:
    """The parameter count in *name* as Ollama writes it ("8B", "135M"): the first
    count in billions, else the first in millions, else ``""``."""
    found = [(m.group(1).lower(), m.group(2).upper()) for m in _PARAM_SIZE_RE.finditer(name)]
    for wanted in ("B", "M"):
        for count, unit in found:
            if unit == wanted:
                return f"{count}{unit}"
    return ""


def _entry_file_name(entry: dict) -> str:
    """The base name of a registry entry's weights path, or ``""``."""
    raw = str(entry.get("path") or "").replace("\\", "/").rstrip("/")
    return raw.rsplit("/", 1)[-1]


def _entry_details(entry: dict, fmt: str) -> dict[str, Any]:
    """Ollama ``details`` for a registry entry. ``parameter_size`` and
    ``quantization_level`` come from the weights' file or folder name and are
    ``""`` when the name carries none."""
    from localm.model_manager.gguf import quant_label
    arch = entry.get("architecture")
    name = _entry_file_name(entry)
    return P.model_details(fmt=fmt, family=arch if isinstance(arch, str) else "",
                           parameter_size=_parameter_size(name),
                           quantization_level=quant_label(name))


def _tag_object(name: str, entry: dict, facts: tuple[int, Optional[float], str]) -> dict:
    size, mtime, fmt = facts
    return {
        "name": name,
        "model": name,
        "modified_at": P.iso_from_timestamp(mtime if mtime is not None else 0),
        "size": size,
        "digest": P.digest_of(entry, name),
        "details": _entry_details(entry, fmt),
    }


def register(app: FastAPI, ctx) -> None:
    require_scope = _hs.require_scope
    _require_auth = _hs._require_auth
    chat_scope = [Depends(require_scope(scopes.CHAT))]
    read_models = [Depends(require_scope(scopes.MODELS_READ))]
    read_or_chat = [Depends(_hs.require_any_scope(scopes.MODELS_READ, scopes.CHAT))]
    write_models = [Depends(require_scope(scopes.MODELS_WRITE))]

    def route(path: str, *, methods: list, **kwargs):
        def register_route(fn):
            app.router.add_api_route(path, fn, methods=methods,
                                     route_class_override=OllamaRoute, **kwargs)
            return fn
        return register_route

    def _registry_names() -> set[str]:
        from localm.config import load_registry
        registry = load_registry()
        _hs.prune_removed_models(registry)
        names = set(registry)
        if _hs._default_model_name:
            names.add(_hs._default_model_name)
        return names

    def _canonical(name: str) -> str:
        return P.resolve_model_name(name, _registry_names())

    def _note_ignored(plan: P.Plan, req: Any) -> None:
        ignored = plan.ignored_options + P.unknown_fields(req)
        if ignored:
            from localm.debuglog import logger as _dbg
            _dbg.debug("ollama request keys ignored: %s", ", ".join(ignored))

    # ---------------------------------------------------------------- #
    #  Reads                                                            #
    # ---------------------------------------------------------------- #

    @route("/api/version", methods=["HEAD"], include_in_schema=False, dependencies=[Depends(_require_auth)])
    @route("/api/version", methods=["GET"], dependencies=[Depends(_require_auth)])
    async def ollama_version():
        return {"version": localm.__version__}

    async def _only_model(request: Request) -> tuple[bool, dict | None]:
        """``(True, row)`` for a caller that may chat but not list models, *row*
        being the model that answers it or None; ``(False, None)`` otherwise."""
        if _hs.caller_grants(request, scopes.MODELS_READ):
            return False, None
        return True, await _hs.model_in_use()

    @route("/api/tags", methods=["HEAD"], include_in_schema=False, dependencies=read_or_chat)
    @route("/api/tags", methods=["GET"], dependencies=read_or_chat)
    async def ollama_tags(request: Request):
        from localm.config import load_registry
        limited, row = await _only_model(request)
        if limited:
            return {"models": [] if row is None else [
                {"name": row["name"], "model": row["name"],
                 "modified_at": P.iso_from_timestamp(0), "size": 0,
                 "digest": P.digest_of({}, row["name"]), "details": {}}]}
        listed = _listed_models(load_registry())

        def _collect() -> list[dict]:
            return [_tag_object(name, entry, _file_facts(entry))
                    for name, entry in sorted(listed.items())]

        loop = asyncio.get_running_loop()
        return {"models": await loop.run_in_executor(get_plugin_executor(), _collect)}

    @route("/api/ps", methods=["HEAD"], include_in_schema=False, dependencies=read_models)
    @route("/api/ps", methods=["GET"], dependencies=read_models)
    async def ollama_ps():
        from localm.config import load_registry
        registry = load_registry()
        listed = _listed_models(registry)
        loaded = [(name, listed.get(name), engine)
                  for name, engine in list(_hs._engines.items())
                  if engine.loaded and (name in listed or name not in registry)]

        def _collect() -> list[dict]:
            out = []
            ttl = _hs._idle_unload_ttl()
            now = time.monotonic()
            for name, entry, engine in loaded:
                if entry is None:
                    obj = {"name": name, "model": name, "size": 0,
                           "digest": P.digest_of({}, name), "details": {}}
                else:
                    obj = _tag_object(name, entry, _file_facts(entry))
                    obj.pop("modified_at")
                last = _hs._last_activity_per_model.get(name)
                obj["expires_at"] = P.expiry_iso(
                    ttl, None if last is None else now - last)
                capacity = engine.context_capacity()
                if isinstance(capacity, int) and capacity > 0:
                    obj["context_length"] = capacity
                out.append(obj)
            return out

        loop = asyncio.get_running_loop()
        return {"models": await loop.run_in_executor(get_plugin_executor(), _collect)}

    @route("/api/show", methods=["POST"], dependencies=read_or_chat)
    async def ollama_show(req: P.OllamaShowRequest, request: Request):
        from localm.config import load_registry
        from localm.model_manager.capabilities import model_capabilities
        name = P.request_model_name(req)
        limited, row = await _only_model(request)
        if limited:
            if row is None or P.resolve_model_name(name, {row["name"]}) != row["name"]:
                raise P.OllamaError(403, f"Key lacks required scope: {scopes.MODELS_READ}")
            return {"modelfile": "", "parameters": "", "template": "", "details": {},
                    "model_info": {}, "modified_at": P.iso_from_timestamp(0),
                    "capabilities": ["completion"] + (["vision"] if row.get("vision") else [])}
        registry = load_registry()
        listed = _listed_models(registry)
        name = P.resolve_model_name(name, listed)
        entry = listed.get(name)
        if entry is None:
            raise P.OllamaError(404, f"model '{name}' not found")

        def _collect() -> dict:
            facts = _file_facts(entry)
            caps = model_capabilities(name, reg=registry if name in registry else listed)
            if entry.get("model_type") == "embedding":
                capabilities = ["embedding"]
            else:
                capabilities = ["completion"]
                if caps.get("tool_use"):
                    capabilities.append("tools")
            if caps.get("vision"):
                capabilities.append("vision")
            if caps.get("reasoning") and "embedding" not in capabilities:
                capabilities.append("thinking")
            info: dict[str, Any] = {}
            arch = entry.get("architecture")
            if isinstance(arch, str) and arch:
                info["general.architecture"] = arch
                if isinstance(caps.get("context_length"), int):
                    info[f"{arch}.context_length"] = caps["context_length"]
            return {
                "modelfile": "",
                "parameters": "",
                "template": "",
                "details": _entry_details(entry, facts[2]),
                "model_info": info,
                "modified_at": P.iso_from_timestamp(
                    facts[1] if facts[1] is not None else 0),
                "capabilities": capabilities,
            }

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(get_plugin_executor(), _collect)

    # ---------------------------------------------------------------- #
    #  Chat and generate                                                #
    # ---------------------------------------------------------------- #

    def _require_unload_allowed(request: Request) -> None:
        """The management gate for unloading a model: the models:write scope
        when keys exist; in open mode, the GUI shell token (or this instance's
        attach token) on a same-origin or origin-less request, as
        POST /v1/models/unload requires."""
        from localm.auth import ct_equal, require_auth_enabled
        _hs._enforce_request(request, scopes.MODELS_WRITE)
        if not _hs.request_is_open(request) or require_auth_enabled():
            return
        presented = _hs._bearer_token(request)
        state = request.app.state
        token_ok = any(t and ct_equal(presented, t) for t in (
            getattr(state, "shell_token", None), getattr(state, "instance_token", None)))
        origin = request.headers.get("origin")
        foreign = bool(origin) and (
            origin.split("://", 1)[-1] != request.headers.get("host", ""))
        if not token_ok or foreign:
            raise P.OllamaError(
                403, "Unloading a model with no API key configured requires the "
                     "localm GUI shell on this machine, or an API key (run "
                     "'localm key generate').")

    async def _load_or_unload(request: Request, name: str, unload: bool,
                              kind: str, *, force: bool = False,
                              may_load: bool = True) -> JSONResponse:
        """Load model *name*, or unload it when *unload*. A busy model is
        unloaded only with *force*, which stops its requests in flight;
        without it the unload answers 409 and leaves the model loaded. Without
        *may_load* a model that is not loaded answers 409 instead of being loaded."""
        resolved = _canonical(name)
        peer_routed = peer_routing.get_route(resolved) is not None
        if unload:
            _require_unload_allowed(request)
            if peer_routed:
                raise P.OllamaError(
                    409, f"model '{name}' is served by another localm instance; "
                         "unload it there")
            if resolved not in _registry_names():
                raise P.OllamaError(404, f"model '{name}' not found")
            result = await _hs.unload_one_model(resolved, force=force)
            if isinstance(result, dict) and result.get("status") in (
                    "confirm_required", "in_use"):
                raise P.OllamaError(
                    409, f"model '{name}' is in use; retry when its requests "
                         "finish, or send \"force\": true to stop them and unload it")
        elif not peer_routed:
            if not may_load:
                _hs.require_loaded(resolved)
            try:
                await _hs.get_engine(resolved)
            except HTTPException as exc:
                if exc.status_code == 404:
                    raise P.OllamaError(404, f"model '{name}' not found") from None
                raise
        return JSONResponse(P.reply_object(
            kind, name, done=True, reason="unload" if unload else "load"))

    async def _unload_after_reply(request: Request, name: str, reply: Response,
                                  force: bool) -> Response:
        """Unload *name* once *reply* has been sent. A caller without the
        unload permission is answered normally and the model stays loaded; the
        reply says so in `x-localm-keep-alive`."""
        try:
            _require_unload_allowed(request)
        except (P.OllamaError, HTTPException):
            reply.headers["x-localm-keep-alive"] = "ignored: unloading needs models:write"
            return reply
        resolved = _canonical(name)
        if peer_routing.get_route(resolved) is not None:
            return reply

        async def _unload() -> None:
            await _hs.unload_one_model(resolved, force=force)

        reply.background = BackgroundTask(_unload)
        return reply

    async def _run_chat(request: Request, plan: P.Plan, kind: str, name: str):
        started = time.perf_counter()
        try:
            chat_req = ChatRequest(**plan.body)
        except ValidationError as exc:
            raise P.OllamaError(400, validation_text(exc.errors())) from None
        derived = derived_request(
            request, "/v1/chat/completions", json.dumps(plan.body).encode("utf-8"))
        inner = await _endpoint(request.app, "/v1/chat/completions")(chat_req, derived)
        return await _reply(inner, plan, kind, name, started)

    async def _run_completion(request: Request, plan: P.Plan, kind: str, name: str):
        started = time.perf_counter()
        try:
            completion_req = CompletionRequest(**plan.body)
        except ValidationError as exc:
            raise P.OllamaError(400, validation_text(exc.errors())) from None
        derived = derived_request(
            request, "/v1/completions", json.dumps(plan.body).encode("utf-8"))
        reported = Response()
        inner = await _endpoint(request.app, "/v1/completions")(
            completion_req, derived, reported)
        if not isinstance(inner, Response):
            inner = JSONResponse(inner, headers={
                k: v for k, v in reported.headers.items()
                if k.lower().startswith("x-localm-")})
        return await _reply(inner, plan, kind, name, started)

    async def _reply(inner: Response, plan: P.Plan, kind: str, name: str,
                     started: float):
        body_iterator = getattr(inner, "body_iterator", None)
        if inner.status_code >= 400:
            raise P.OllamaError(inner.status_code, await _error_text(inner))
        if body_iterator is not None and plan.stream:
            headers = {k: v for k, v in inner.headers.items()
                       if k.lower().startswith("x-localm-")}
            headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            return StreamingResponse(
                P.ndjson_stream(
                    P.iter_sse_json(body_iterator), kind=kind, model=name,
                    want_thinking=plan.want_thinking, started=started),
                media_type=_NDJSON, headers=headers)
        raw = (await collect_body(body_iterator)
               if body_iterator is not None else bytes(inner.body))
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            raise P.OllamaError(
                502, "the model route returned a reply that is not JSON") from None
        total_ns = int((time.perf_counter() - started) * 1_000_000_000)
        headers = {k: v for k, v in inner.headers.items()
                   if k.lower().startswith("x-localm-")}
        return JSONResponse(P.completion_to_reply(
            kind, data, name, want_thinking=plan.want_thinking, total_ns=total_ns),
            headers=headers)

    async def _error_text(inner: Response) -> str:
        body_iterator = getattr(inner, "body_iterator", None)
        raw = (await collect_body(body_iterator)
               if body_iterator is not None else bytes(inner.body))
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            return raw.decode("utf-8", "replace")[:500] or "request failed"
        if isinstance(data, dict):
            return str(data.get("detail") or data.get("error") or "request failed")
        return "request failed"

    @route("/api/chat", methods=["POST"], dependencies=chat_scope)
    async def ollama_chat(req: P.OllamaChatRequest, request: Request):
        name = P.request_model_name(req)
        if not req.messages:
            return await _load_or_unload(
                request, name, P.keep_alive_is_zero(req.keep_alive), "chat",
                force=P.unload_forced(req), may_load=req.load_model is not False)
        plan = P.plan_chat(req, _canonical(name))
        _note_ignored(plan, req)
        reply = await _run_chat(request, plan, "chat", name)
        if P.keep_alive_is_zero(req.keep_alive):
            return await _unload_after_reply(request, name, reply, P.unload_forced(req))
        return reply

    @route("/api/generate", methods=["POST"], dependencies=chat_scope)
    async def ollama_generate(req: P.OllamaGenerateRequest, request: Request):
        name = P.request_model_name(req)
        if not req.prompt and not req.images:
            return await _load_or_unload(
                request, name, P.keep_alive_is_zero(req.keep_alive), "generate",
                force=P.unload_forced(req), may_load=req.load_model is not False)
        plan = P.plan_generate(req, _canonical(name))
        _note_ignored(plan, req)
        if plan.raw:
            reply = await _run_completion(request, plan, "generate", name)
        else:
            reply = await _run_chat(request, plan, "generate", name)
        if P.keep_alive_is_zero(req.keep_alive):
            return await _unload_after_reply(request, name, reply, P.unload_forced(req))
        return reply


    # ---------------------------------------------------------------- #
    #  Embeddings                                                       #
    # ---------------------------------------------------------------- #

    async def _embed(request: Request, req: P.OllamaEmbedRequest,
                     texts: list[str]) -> tuple[list[list[float]], int, int]:
        name = P.request_model_name(req)
        if req.dimensions is not None:
            raise P.OllamaError(400, "dimensions is not supported")
        started = time.perf_counter()
        result = await _endpoint(request.app, "/v1/embeddings")(
            EmbeddingRequest(model=_canonical(name), input=texts), request)
        vectors = [item["embedding"] for item in result["data"]]
        if len(vectors) != len(texts):
            raise P.OllamaError(
                502, f"the embedding model returned {len(vectors)} vectors for "
                     f"{len(texts)} inputs")
        tokens = int((result.get("usage") or {}).get("prompt_tokens") or 0)
        return vectors, tokens, int((time.perf_counter() - started) * 1_000_000_000)

    def _embed_model_known(name: str) -> bool:
        from localm.config import load_config
        resolved = _canonical(name)
        if resolved in _registry_names() or peer_routing.get_route(resolved) is not None:
            return True
        return resolved == str(load_config().get("embedding_model") or "").strip()

    @route("/api/embed", methods=["POST"], dependencies=[Depends(_require_auth)])
    async def ollama_embed(req: P.OllamaEmbedRequest, request: Request):
        if req.input is None:
            raise P.OllamaError(400, "input is required")
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        name = P.request_model_name(req)
        if not texts:
            if req.dimensions is not None:
                raise P.OllamaError(400, "dimensions is not supported")
            if not _embed_model_known(name):
                raise P.OllamaError(404, f"model '{name}' not found")
            return {"model": name, "embeddings": []}
        vectors, tokens, total_ns = await _embed(request, req, texts)
        out = {"model": name, "embeddings": vectors, "total_duration": total_ns}
        if tokens > 0:
            out["prompt_eval_count"] = tokens
        return out

    @route("/api/embeddings", methods=["POST"], dependencies=[Depends(_require_auth)])
    async def ollama_embeddings(req: P.OllamaEmbedRequest, request: Request):
        if req.prompt is None:
            raise P.OllamaError(400, "prompt is required")
        vectors, _tokens, _ns = await _embed(request, req, [req.prompt])
        return {"embedding": vectors[0]}

    # ---------------------------------------------------------------- #
    #  Model management                                                 #
    # ---------------------------------------------------------------- #

    @route(P.COPY_PATH, methods=["POST"], dependencies=write_models)
    async def ollama_copy(req: P.OllamaCopyRequest):
        from localm.config import load_registry
        from localm.model_manager.registry import _sanitize_name, alias_model
        source, destination = (req.source or "").strip(), (req.destination or "").strip()
        if not source or not destination:
            raise P.OllamaError(400, "source and destination are required")
        registry = load_registry()
        source = P.resolve_model_name(source, registry)
        if source not in registry:
            raise P.OllamaError(404, f"model '{source}' not found")
        if _sanitize_name(destination) != destination:
            raise P.OllamaError(
                400, f"'{destination}' is not a usable model name; use letters, "
                     "digits, '.', '_' and '-'")
        if destination in registry:
            raise P.OllamaError(409, f"model '{destination}' already exists")
        loop = asyncio.get_running_loop()
        ok = await loop.run_in_executor(
            get_plugin_executor(), alias_model, source, destination)
        if not ok:
            raise P.OllamaError(500, f"could not register '{destination}'")
        return {"status": "success"}

    unsupported = {
        "/api/pull": "localm does not pull from the Ollama registry; download a "
                     "model with `localm pull <owner/repo:file.gguf>` or the GUI.",
        "/api/push": "localm has no model registry to push to.",
        "/api/create": "Modelfile creation is not supported; register a GGUF with "
                       "`localm pull <path or spec>`.",
        "/api/delete": "remove a model with `localm rm <model>` or the GUI.",
    }

    def _refusal(path: str):
        message = unsupported[path]

        async def _handler():
            raise P.OllamaError(501, message)
        return _handler

    for _path, _method in (("/api/pull", "POST"), ("/api/push", "POST"),
                           ("/api/create", "POST"), ("/api/delete", "DELETE")):
        app.router.add_api_route(
            _path, _refusal(_path), methods=[_method], dependencies=write_models,
            include_in_schema=False, route_class_override=OllamaRoute)

    @route(P.BLOBS_PREFIX + "{digest}", methods=["POST", "HEAD"],
                   dependencies=write_models, include_in_schema=False)
    async def ollama_blobs(digest: str):
        raise P.OllamaError(
            501, "blob upload is only used by /api/create, which is not supported")

