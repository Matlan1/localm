# SPDX-License-Identifier: AGPL-3.0-or-later
"""Characterization of the app ``create_app()`` assembles.

Pins the assembled app as behaviour rather than source text: the route set for
both ``api_landing`` shapes, every route's dependency tree with the scope each
gate enforces, the middleware stack order, the exception handlers and the
response each one produces, the ``app.state`` fields assembly sets and the ones
its own middleware, handlers and lifespan read back, the plugin-attach failure
path, and the engine ``create_app(engine)`` publishes to the module globals.
Changing any of these means changing the matching expected table or assertion
in this file.
"""

import inspect
import logging
import sys
from typing import Optional

import pytest
from fastapi import HTTPException, Request
from fastapi.exception_handlers import websocket_request_validation_exception_handler
from fastapi.exceptions import RequestValidationError, WebSocketRequestValidationError
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Mount, Route, WebSocketRoute, compile_path

from localm.config import ConfigLockTimeout
from localm.inference.http_server import create_app

# --------------------------------------------------------------------------- #
# Route walk
# --------------------------------------------------------------------------- #


def _label(call) -> str:
    """One dependency as a label: ``scope:<scope>`` for a ``require_scope``
    gate, ``owner`` for a ``require_owner`` gate, ``auth`` for
    ``_require_auth``, ``fs_host`` for ``require_fs_host``, and the callable's
    ``__name__`` for anything else."""
    qualname = getattr(call, "__qualname__", "")
    if qualname == "require_scope.<locals>.dep":
        return "scope:" + inspect.getclosurevars(call).nonlocals["scope"]
    if qualname == "require_any_scope.<locals>.dep":
        return "any:" + "|".join(inspect.getclosurevars(call).nonlocals["wanted"])
    if qualname == "require_owner.<locals>.dep":
        return "owner"
    return {"_require_auth": "auth", "require_fs_host": "fs_host"}.get(
        qualname, getattr(call, "__name__", repr(call)))


def _dependency_labels(dependant) -> tuple:
    """Every dependency in *dependant*'s tree as a label, depth-first, each
    dependency listed before its own sub-dependencies."""
    labels = []
    for sub in dependant.dependencies:
        labels.append(_label(sub.call))
        labels.extend(_dependency_labels(sub))
    return tuple(labels)


def _expand_context(ctx) -> list:
    """Rows for one effective route of an included router; its dependant
    carries the include-level dependencies."""
    if ctx.starlette_route is not None:
        return _expand(ctx.starlette_route)
    if isinstance(ctx.original_route, APIRoute):
        return [("api", method, ctx.path, ctx.dependant) for method in sorted(ctx.methods)]
    raise AssertionError(
        f"unclassified included route {type(ctx.original_route).__name__}")


def _expand(route) -> list:
    """``(kind, method, path, dependant)`` for each endpoint *route* serves,
    descending into lazily included routers (``include_router``). A Starlette
    route without a method list serves every method and yields method ``*``.
    Raises on a route type it cannot classify."""
    if hasattr(route, "original_route") and hasattr(route, "starlette_route"):
        return _expand_context(route)
    contexts = getattr(route, "effective_route_contexts", None)
    if callable(contexts):
        return [row for ctx in contexts() for row in _expand_context(ctx)]
    if isinstance(route, APIRoute):
        return [("api", method, route.path, route.dependant)
                for method in sorted(route.methods)]
    if isinstance(route, APIWebSocketRoute):
        return [("websocket", "WS", route.path, route.dependant)]
    if isinstance(route, WebSocketRoute):
        return [("websocket", "WS", route.path, None)]
    if isinstance(route, Route):
        if route.methods is None:
            return [("route", "*", route.path, None)]
        return [("route", method, route.path, None) for method in sorted(route.methods)]
    if isinstance(route, Mount):
        return [("mount", "*", route.path, None)]
    raise AssertionError(f"unclassified route type {type(route).__name__}")


def _route_table(app) -> dict:
    """``{(kind, method, path): dependency labels}`` for everything *app*
    serves, low-priority routes (FastAPI's ``frontend()`` group, including
    those of included routers) as well. Raises when two routes serve the same
    method and path."""
    candidates = list(app.router.routes)
    low_priority = getattr(app.router, "_iter_low_priority_routes", None)
    if callable(low_priority):
        candidates.extend(low_priority())
    table = {}
    for route in candidates:
        for kind, method, path, dependant in _expand(route):
            key = (kind, method, path)
            assert key not in table, f"{method} {path} is served by two routes"
            table[key] = () if dependant is None else _dependency_labels(dependant)
    return table


def _is_param(segment: str) -> bool:
    return segment.startswith("{") and segment.endswith("}")


def _concrete(template: str) -> str:
    """A request path for a route template: every ``{param}`` becomes ``x``."""
    return "/".join("x" if _is_param(seg) else seg for seg in template.split("/"))


def _templates_overlap(a: str, b: str) -> bool:
    """True when some request path matches both templates. Each ``{param}``
    matches exactly one path segment."""
    sa, sb = a.split("/"), b.split("/")
    return len(sa) == len(sb) and all(
        x == y or _is_param(x) or _is_param(y) for x, y in zip(sa, sb, strict=True))


def _describe(keys) -> str:
    return "\n".join(f"    {key}" for key in sorted(keys)) or "    (none)"


# --------------------------------------------------------------------------- #
# Expected route tables
# --------------------------------------------------------------------------- #

# The API docs.
_DOCS_ROUTES = {
    ("route", method, path): ()
    for path in ("/openapi.json", "/docs", "/docs/swagger-ui.js", "/docs/swagger-ui.css", "/redoc")
    for method in ("GET", "HEAD")
}

# create_app() itself plus localm/inference/routes/*.py.
_KERNEL_ROUTES = {
    **_DOCS_ROUTES,
    ("api", "GET", "/debug/stacks"): ("fs_host",),
    # routes/models.py
    ("api", "GET", "/v1/models"): ("any:models:read|chat",),
    ("api", "GET", "/v1/models/{model_id}"): ("any:models:read|chat",),
    ("api", "POST", "/v1/models/unload"): ("scope:models:write",),
    ("api", "POST", "/v1/models/rename"): ("scope:models:write",),
    ("api", "POST", "/v1/models/load"): ("scope:models:write",),
    ("api", "GET", "/v1/models/{model_id}/hold"): ("scope:models:read",),
    # routes/system.py
    ("api", "GET", "/health"): (),
    ("api", "GET", "/whoami"): (),
    ("api", "POST", "/v1/surfaces/gui"): (),
    ("api", "GET", "/localm-ca.crt"): (),
    # routes/session.py
    ("api", "GET", "/api/session"): (),
    ("api", "POST", "/api/session"): (),
    ("api", "POST", "/api/session/logout"): (),
    ("api", "POST", "/api/auth/key/clear"): ("scope:admin",),
    ("api", "POST", "/api/auth/key/rotate"): ("scope:admin",),
    # routes/config.py
    ("api", "GET", "/v1/config"): ("any:config:read|chat",),
    ("api", "GET", "/v1/config/schema"): ("scope:config:read",),
    ("api", "PATCH", "/v1/config"): ("scope:config:write",),
    ("api", "GET", "/v1/media/config"): ("scope:config:read",),
    ("api", "POST", "/v1/media/config/{name}"): ("scope:config:write",),
    ("api", "GET", "/v1/tts/config"): ("scope:config:read",),
    ("api", "POST", "/v1/tts/config"): ("scope:config:write",),
    ("api", "GET", "/v1/plugins/settings"): ("scope:config:read",),
    ("api", "POST", "/v1/plugins/{name}/settings"): ("scope:config:write",),
    ("api", "GET", "/v1/comfy/status"): ("scope:config:read",),
    ("api", "POST", "/v1/comfy/stop"): ("scope:config:write",),
    ("api", "POST", "/v1/comfy/restart"): ("scope:config:write",),
    # routes/keys.py
    ("api", "GET", "/v1/keys"): ("scope:keys:admin",),
    ("api", "POST", "/v1/keys"): ("scope:keys:admin",),
    ("api", "DELETE", "/v1/keys/{key_id}"): ("scope:keys:admin",),
    ("api", "PATCH", "/v1/keys/{key_id}"): ("scope:keys:admin",),
    ("api", "GET", "/v1/keys/{key_id}/memory"): ("scope:keys:admin",),
    ("api", "DELETE", "/v1/keys/{key_id}/memory"): ("scope:keys:admin",),
    ("api", "DELETE", "/v1/keys/{key_id}/provider-keys"): ("scope:keys:admin",),
    # routes/gpu.py
    ("api", "POST", "/v1/instances/cooperate-unload"): (),
    ("api", "POST", "/v1/instances/vouch"): (),
    ("api", "GET", "/v1/instances/status"): (),
    ("api", "POST", "/v1/instances/status"): (),
    # routes/peer_routing.py
    ("api", "GET", "/v1/models/{model_id}/peer-offer"): ("scope:models:read",),
    ("api", "POST", "/v1/models/{model_id}/peer-route"): ("scope:models:write",),
    ("api", "DELETE", "/v1/models/{model_id}/peer-route"): ("scope:models:write",),
    # routes/admin.py
    ("api", "POST", "/v1/server/shutdown"): ("scope:config:write",),
    ("api", "POST", "/v1/server/restart"): ("scope:config:write",),
    ("api", "GET", "/v1/server/saving"): ("auth",),
    ("api", "POST", "/v1/server/saving/cancel"): ("scope:config:write",),
    ("api", "GET", "/v1/server/stall-stacks"): ("scope:admin",),
    ("api", "POST", "/api/bug-report"): ("scope:config:write",),
    ("api", "POST", "/api/feedback"): ("scope:config:write",),
    ("api", "POST", "/api/bug-report/edit"): ("scope:config:write",),
    ("api", "POST", "/api/bug-report/send"): ("scope:config:write",),
    ("api", "GET", "/api/bug-report/attachments/capability"): ("scope:config:write",),
    ("api", "POST", "/api/bug-report/attachments"): ("scope:config:write",),
    ("api", "GET", "/api/bug-report/attachments"): ("scope:config:write",),
    ("api", "DELETE", "/api/bug-report/attachments/{attachment_id}"): ("scope:config:write",),
    ("api", "GET", "/api/issues"): ("scope:config:read",),
    ("api", "GET", "/api/update/check"): ("scope:config:read",),
    ("api", "GET", "/api/update/releases"): ("scope:config:read",),
    ("api", "GET", "/api/changelog"): ("scope:config:read",),
    ("api", "POST", "/api/update/apply"): ("scope:config:write",),
    ("api", "GET", "/api/update/parts"): ("scope:config:read",),
    ("api", "POST", "/api/update/repair"): ("scope:config:write",),
    ("api", "GET", "/api/integrity"): ("scope:config:read",),
    ("api", "POST", "/api/integrity/check"): ("scope:config:write",),
    ("api", "POST", "/api/integrity/keep"): ("scope:config:write",),
    ("api", "POST", "/api/integrity/repair"): ("scope:config:write",),
    ("api", "GET", "/api/update/rollback"): ("scope:config:read",),
    ("api", "POST", "/api/update/rollback"): ("scope:config:write",),
    # routes/chat.py
    ("api", "POST", "/v1/chat/completions"): ("scope:chat",),
    ("api", "POST", "/v1/embeddings"): ("auth",),
    ("api", "POST", "/v1/rerank"): ("auth",),
    ("api", "POST", "/v1/completions"): ("scope:chat",),
    # routes/ollama.py
    ("api", "GET", "/api/version"): ("auth",),
    ("api", "GET", "/api/tags"): ("any:models:read|chat",),
    ("api", "GET", "/api/ps"): ("scope:models:read",),
    ("api", "HEAD", "/api/version"): ("auth",),
    ("api", "HEAD", "/api/tags"): ("any:models:read|chat",),
    ("api", "HEAD", "/api/ps"): ("scope:models:read",),
    ("api", "POST", "/api/show"): ("any:models:read|chat",),
    ("api", "POST", "/api/chat"): ("scope:chat",),
    ("api", "POST", "/api/generate"): ("scope:chat",),
    ("api", "POST", "/api/embed"): ("auth",),
    ("api", "POST", "/api/embeddings"): ("auth",),
    ("api", "POST", "/api/copy"): ("scope:models:write",),
    ("api", "POST", "/api/pull"): ("scope:models:write",),
    ("api", "POST", "/api/push"): ("scope:models:write",),
    ("api", "POST", "/api/create"): ("scope:models:write",),
    ("api", "DELETE", "/api/delete"): ("scope:models:write",),
    ("api", "POST", "/api/blobs/{digest}"): ("scope:models:write",),
    ("api", "HEAD", "/api/blobs/{digest}"): ("scope:models:write",),
    # routes/anthropic.py
    ("api", "POST", "/v1/messages"): ("scope:chat",),
    ("api", "POST", "/v1/messages/count_tokens"): ("scope:chat",),
    # routes/responses.py
    ("api", "POST", "/v1/responses"): ("scope:chat",),
}

# attach_engine(): plugin management, plugin dependency install, background jobs.
_PLUGIN_ENGINE_ROUTES = {
    ("api", "GET", "/api/plugins"): ("scope:plugins:read",),
    ("api", "POST", "/api/plugins/{name}/install"): ("scope:plugins:admin",),
    ("api", "POST", "/api/plugins/install-external"): ("scope:plugins:admin",),
    ("api", "POST", "/api/plugins/{name}/uninstall"): ("scope:plugins:admin",),
    ("api", "POST", "/api/plugins/refresh"): ("scope:plugins:admin",),
    ("api", "POST", "/api/plugins/{name}/refresh"): ("scope:plugins:admin",),
    ("api", "POST", "/api/plugins/{name}/enable"): ("scope:plugins:admin",),
    ("api", "POST", "/api/plugins/{name}/disable"): ("scope:plugins:admin",),
    ("api", "POST", "/api/plugins/{name}/install-deps"): ("scope:plugins:admin",),
    ("api", "GET", "/api/plugins/{name}/install-deps/events"): ("scope:plugins:admin",),
    ("api", "GET", "/api/activity"): ("auth",),
    ("api", "GET", "/api/jobs/{job_id}/events"): ("auth", "owner", "_resolve_job"),
    ("api", "POST", "/api/jobs/{job_id}/cancel"): ("auth", "owner", "_resolve_job"),
}

# The preinstalled chat plugin, mounted through PluginHost.mount_router().
_CHAT_PLUGIN_ROUTES = {
    ("api", "GET", "/api/conversations"): ("scope:chat",),
    ("api", "GET", "/api/conversations/{conv_id}"): ("scope:chat",),
    ("api", "PUT", "/api/conversations/{conv_id}"): ("scope:chat",),
    ("api", "DELETE", "/api/conversations/{conv_id}"): ("scope:chat",),
    ("api", "GET", "/api/prompts"): ("scope:chat",),
    ("api", "PUT", "/api/prompts/{name}"): ("scope:chat",),
    ("api", "DELETE", "/api/prompts/{name}"): ("scope:chat",),
    ("api", "POST", "/api/chat/extract"): ("scope:chat",),
}

_API_LANDING_ROUTES = {("api", "GET", "/"): (), ("api", "HEAD", "/"): ()}


def _expected_routes(api_landing: bool) -> dict:
    table = {**_KERNEL_ROUTES, **_PLUGIN_ENGINE_ROUTES, **_CHAT_PLUGIN_ROUTES}
    if api_landing:
        table.update(_API_LANDING_ROUTES)
    return table


_SHAPES = pytest.mark.parametrize(
    "api_landing", [False, True], ids=["gui-shape", "api-landing"])

# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@_SHAPES
def test_route_set(api_landing):
    actual = _route_table(create_app(None, api_landing=api_landing)).keys()
    expected = _expected_routes(api_landing).keys()
    assert actual == expected, (
        "create_app() serves a different route set.\n  no longer served:\n"
        + _describe(expected - actual) + "\n  newly served:\n"
        + _describe(actual - expected)
        + "\nUpdate the expected tables in this file if the change is intended.")


@_SHAPES
def test_route_dependencies(api_landing):
    actual = _route_table(create_app(None, api_landing=api_landing))
    expected = _expected_routes(api_landing)
    changed = sorted(
        f"    {key}: expected {expected[key]}, got {actual[key]}"
        for key in actual.keys() & expected.keys() if actual[key] != expected[key])
    assert not changed, (
        "route dependencies changed:\n" + "\n".join(changed)
        + "\nUpdate the expected tables in this file if the change is intended.")


# Served, but left out of the OpenAPI schema (``include_in_schema=False``).
_HIDDEN_FROM_SCHEMA = {
    ("GET", "/api/session"),
    ("GET", "/debug/stacks"),
    ("GET", "/localm-ca.crt"),
    ("GET", "/v1/models/{model_id}/hold"),
    ("GET", "/whoami"),
    ("POST", "/api/auth/key/clear"),
    ("POST", "/api/auth/key/rotate"),
    ("POST", "/api/session"),
    ("POST", "/api/session/logout"),
    ("POST", "/v1/instances/cooperate-unload"),
    ("POST", "/v1/instances/vouch"),
    ("GET", "/v1/instances/status"),
    ("POST", "/v1/instances/status"),
    ("POST", "/v1/surfaces/gui"),
    ("POST", "/api/pull"),
    ("POST", "/api/push"),
    ("POST", "/api/create"),
    ("DELETE", "/api/delete"),
    ("POST", "/api/blobs/{digest}"),
    ("HEAD", "/api/blobs/{digest}"),
    ("HEAD", "/api/version"),
    ("HEAD", "/api/tags"),
    ("HEAD", "/api/ps"),
}


@_SHAPES
def test_schema_documents_every_walked_route_except_the_hidden_ones(api_landing):
    app = create_app(None, api_landing=api_landing)
    documented = {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if method.upper() in {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
    }
    walked = {(method, path) for kind, method, path in _route_table(app) if kind == "api"}
    hidden = _HIDDEN_FROM_SCHEMA | ({("GET", "/"), ("HEAD", "/")} if api_landing else set())
    assert ("GET", "/api/conversations") in documented
    assert documented <= walked, (
        "the route walk misses operations the OpenAPI schema documents:\n"
        + _describe(documented - walked))
    assert walked - documented == hidden, (
        "routes hidden from the OpenAPI schema changed.\n  expected hidden, now documented:\n"
        + _describe(hidden - (walked - documented)) + "\n  newly hidden:\n"
        + _describe((walked - documented) - hidden))


@_SHAPES
def test_no_two_routes_serving_one_method_match_the_same_path(api_landing):
    routes = [(method, path) for kind, method, path in
              _route_table(create_app(None, api_landing=api_landing))
              if kind in ("api", "route")]
    unsupported = sorted({path for _, path in routes for seg in path.split("/")
                          if "{" in seg and (not _is_param(seg) or ":" in seg)})
    assert not unsupported, (
        f"templates with a partial or converter segment {unsupported}; extend "
        "_templates_overlap to cover them")
    for _, path in routes:
        assert compile_path(path)[0].match(_concrete(path)), path
    overlaps = sorted(
        f"    {method} {path} and {other}"
        for method, path in routes
        for other_method, other in routes
        if method == other_method and path < other and _templates_overlap(path, other))
    assert not overlaps, "routes that match a common path:\n" + "\n".join(overlaps)


def test_api_landing_root_redirects_to_the_docs():
    landing = TestClient(create_app(None, api_landing=True)).get(
        "/", follow_redirects=False)
    assert (landing.status_code, landing.headers["location"]) == (307, "/docs")
    assert TestClient(create_app(None)).get("/").status_code == 404


# One route per gate label, as (method, template, JSON body). Each request is
# one its handler only reads from or refuses before writing anything.
_GATE_PROBES = {
    "any:config:read|chat": ("GET", "/v1/config", None),
    "any:models:read|chat": ("GET", "/v1/models", None),
    "auth": ("POST", "/v1/embeddings", {}),
    "fs_host": ("GET", "/debug/stacks", None),
    "scope:admin": ("POST", "/api/auth/key/rotate", {"key": 0}),
    "scope:chat": ("GET", "/api/conversations", None),
    "scope:config:read": ("GET", "/v1/config/schema", None),
    "scope:config:write": ("PATCH", "/v1/config", []),
    "scope:keys:admin": ("GET", "/v1/keys", None),
    "scope:models:read": ("GET", "/v1/models/{model_id}/peer-offer", None),
    "scope:models:write": ("DELETE", "/v1/models/{model_id}/peer-route", None),
    "scope:plugins:admin": ("POST", "/api/plugins/{name}/enable", None),
    "scope:plugins:read": ("GET", "/api/plugins", None),
}


def test_every_gate_label_is_enforced_with_its_scope():
    from localm.inference.app_assembly.errors import error_body
    from localm import auth
    no_scope_key = auth.create_key("characterization", [])["key"]
    app = create_app(None)
    table = _route_table(app)
    gate_labels = {label for labels in table.values() for label in labels
                   if label.startswith(("scope:", "any:")) or label in ("auth", "fs_host")}
    assert gate_labels == set(_GATE_PROBES), (
        "gate labels in use changed; give every label a probe route in "
        f"_GATE_PROBES: in use {sorted(gate_labels)}")

    client = TestClient(app)
    for label, (method, template, body) in sorted(_GATE_PROBES.items()):
        assert table[("api", method, template)][:1] == (label,), (
            f"{method} {template} no longer starts with the {label} gate")
        url = _concrete(template)
        anonymous = client.request(method, url, json=body)
        path = url.split("?")[0]
        assert (anonymous.status_code, anonymous.json()) == (
            401, error_body(path, 401, "Invalid or missing API key")), f"{label}: {method} {url}"
        if label == "auth":
            continue
        refused = client.request(
            method, url, json=body, headers={"Authorization": f"Bearer {no_scope_key}"})
        detail = ("This key does not have host filesystem access" if label == "fs_host"
                  else "Key lacks required scope: "
                  + label.split(":", 1)[1].replace("|", " or "))
        assert (refused.status_code, refused.json()) == (
            403, error_body(path, 403, detail)), f"{label}: {method} {url}"


# --------------------------------------------------------------------------- #
# Middleware
# --------------------------------------------------------------------------- #

# Outermost first.
_MIDDLEWARE_STACK = (
    ("RequestProgressMiddleware", None),
    ("_DisconnectSignalMiddleware", None),
    ("_BodyStreamCapMiddleware", None),
    ("ConfigReadSlowAnswer", None),
    ("HostHeaderGuard", None),
    ("BaseHTTPMiddleware", "_restart_waits"),
    ("BaseHTTPMiddleware", "_docs_loopback_only"),
    ("BaseHTTPMiddleware", "_security_headers"),
    ("BaseHTTPMiddleware", "_keyless_network_gate"),
    ("BaseHTTPMiddleware", "_origin_guard"),
    ("CORSMiddleware", None),
)
_INNERMOST = (("CredentialRecheckMiddleware", None), ("ClientLeftMiddleware", None),
              ("TypedTextMiddleware", None), ("RequestPrivacyMiddleware", None),
              ("CoderRequestMiddleware", None))


def _middleware_stack(app) -> tuple:
    """``app.user_middleware``, outermost first, as ``(class name, dispatch
    function name or None)``."""
    return tuple((m.cls.__name__, getattr(m.kwargs.get("dispatch"), "__name__", None))
                 for m in app.user_middleware)


@_SHAPES
def test_middleware_stack_order(monkeypatch, api_landing):
    monkeypatch.delenv("LOCALM_DEBUG", raising=False)
    assert _middleware_stack(create_app(None, api_landing=api_landing)) == (
        _MIDDLEWARE_STACK + _INNERMOST)


def test_debug_mode_adds_request_logging_outside_every_other_layer(monkeypatch):
    monkeypatch.setenv("LOCALM_DEBUG", "1")
    assert _middleware_stack(create_app(None)) == (
        (("RequestLogMiddleware", None),) + _MIDDLEWARE_STACK + _INNERMOST)


def test_origin_guard_refusal_carries_security_headers_and_no_cors_grant():
    client = TestClient(create_app(None))
    origin = {"Origin": "http://localhost:5173"}

    allowed = client.get("/v1/models", headers=origin)
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"

    refused = client.post("/api/plugins/refresh", headers=origin)
    assert refused.status_code == 403
    assert refused.json()["detail"].startswith("Cross-origin request refused")
    assert refused.headers["x-content-type-options"] == "nosniff"
    assert refused.headers["content-security-policy"].startswith(
        "default-src 'self'; script-src 'self' blob: 'wasm-unsafe-eval' 'nonce-")
    assert refused.headers["cross-origin-opener-policy"] == "same-origin"
    assert refused.headers["cross-origin-embedder-policy"] == "credentialless"
    assert "access-control-allow-origin" not in refused.headers


def test_security_headers_hand_the_handler_the_nonce_they_send():
    app = create_app(None)

    @app.get("/characterize/nonce")
    async def _nonce(request: Request):
        return {"nonce": request.state.csp_nonce}

    response = TestClient(app).get("/characterize/nonce")
    nonce = response.json()["nonce"]
    assert nonce
    assert f"'nonce-{nonce}'" in response.headers["content-security-policy"]


_DEFAULT_CORS = {"allow_methods": ["*"], "allow_headers": ["*"]}


@pytest.mark.parametrize("cors_origins, expected", [
    (None, {**_DEFAULT_CORS,
            "allow_origin_regex": r"https?://(localhost|127\.0\.0\.1)(:\d+)?"}),
    ([], {**_DEFAULT_CORS,
          "allow_origin_regex": r"https?://(localhost|127\.0\.0\.1)(:\d+)?"}),
    (["https://app.example"], {**_DEFAULT_CORS, "allow_origins": ["https://app.example"]}),
    ("*", {**_DEFAULT_CORS, "allow_origins": ["*"]}),
], ids=["unset", "empty-list", "list", "wildcard"])
def test_cors_middleware_follows_the_cors_origins_setting(cors_origins, expected):
    from localm.config import load_config, save_config
    if cors_origins is not None:
        cfg = load_config()
        cfg["cors_origins"] = cors_origins
        save_config(cfg)
    cors = [m for m in create_app(None).user_middleware
            if m.cls.__name__ == "CORSMiddleware"]
    assert [m.kwargs for m in cors] == [expected]


# --------------------------------------------------------------------------- #
# Exception handlers
# --------------------------------------------------------------------------- #


class _ProbeBody(BaseModel):
    count: int
    flag: bool
    max_tokens: Optional[int] = Field(default=None, ge=1)


def _app_with_probe_routes():
    """A ``create_app(None)`` app plus three routes that raise into its
    exception handlers."""
    app = create_app(None)

    @app.get("/characterize/boom")
    async def _boom():
        raise RuntimeError("characterization detail that must not leak")

    @app.get("/characterize/refuse")
    async def _refuse(detail: str = "characterization refusal"):
        raise HTTPException(status_code=409, detail=detail, headers={"Retry-After": "7"})

    @app.post("/characterize/validate")
    async def _validate(body: _ProbeBody):
        return {"ok": True}

    return app


def _shell_auth(app) -> dict:
    return {"Authorization": f"Bearer {app.state.shell_token}"}


def test_exception_handler_registry():
    handlers = create_app(None).exception_handlers
    from localm.config import ConfigReadSlow
    from localm.inference.backends.base import ChosenCardMissingError
    from localm.inference.load_lease import LoadBusyError
    from localm.memory import FactTooLong
    from localm.storekit import StoreFileBusy
    assert set(handlers) == {Exception, ConfigLockTimeout, StarletteHTTPException,
                             RequestValidationError, WebSocketRequestValidationError,
                             LoadBusyError, ConfigReadSlow, StoreFileBusy, FactTooLong,
                             ChosenCardMissingError}
    assert handlers[WebSocketRequestValidationError] is (
        websocket_request_validation_exception_handler)
    for exc_type in (Exception, StarletteHTTPException, RequestValidationError):
        assert handlers[exc_type].__module__.startswith("localm."), exc_type


def test_unhandled_error_is_a_generic_logged_500(caplog):
    caplog.set_level(logging.ERROR, logger="localm")
    client = TestClient(_app_with_probe_routes(), raise_server_exceptions=False)
    response = client.get("/characterize/boom")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "must not leak" not in response.text
    logged = [r for r in caplog.records
              if r.getMessage() == "unhandled error: GET /characterize/boom"]
    assert len(logged) == 1
    assert logged[0].levelno == logging.ERROR
    assert logged[0].exc_info[0] is RuntimeError


def test_http_exception_keeps_status_detail_and_headers():
    client = TestClient(_app_with_probe_routes())
    refused = client.get("/characterize/refuse")
    assert refused.status_code == 409
    assert refused.json() == {"detail": "characterization refusal"}
    assert refused.headers["retry-after"] == "7"
    missing = client.get("/characterize/missing")
    assert (missing.status_code, missing.json()) == (404, {"detail": "Not Found"})


def test_http_exception_detail_is_logged_only_in_debug_mode(monkeypatch, caplog):
    monkeypatch.delenv("LOCALM_DEBUG", raising=False)
    caplog.set_level(logging.DEBUG, logger="localm")
    client = TestClient(_app_with_probe_routes())

    def refusal_lines():
        return [r.getMessage() for r in caplog.records if " refused " in r.getMessage()]

    client.get("/characterize/refuse")
    assert refusal_lines() == []

    monkeypatch.setenv("LOCALM_DEBUG", "1")
    long_detail = "d" * 600
    response = client.get("/characterize/refuse", params={"detail": long_detail})
    assert response.json() == {"detail": long_detail}
    assert refusal_lines() == [
        f"GET /characterize/refuse refused 409: {'d' * 500} ...[truncated]"]


def test_validation_error_shape():
    app = _app_with_probe_routes()
    client = TestClient(app)
    response = client.post("/characterize/validate", json={"count": "abc"},
                           headers=_shell_auth(app))
    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"detail", "errors"}
    assert [e["loc"] for e in body["errors"]] == [["body", "count"], ["body", "flag"]]
    count_part, flag_part = body["detail"].split("; ")
    assert count_part.startswith("count must be ")
    assert count_part.endswith(" (got 'abc')")
    assert flag_part.startswith("flag ")
    assert "(got" not in flag_part


def test_validation_error_names_max_tokens_like_any_other_field():
    app = _app_with_probe_routes()
    response = TestClient(app).post(
        "/characterize/validate", json={"count": 1, "flag": True, "max_tokens": 0},
        headers=_shell_auth(app))
    assert response.status_code == 422
    assert response.json()["detail"] == "max_tokens must be greater than or equal to 1 (got 0)"


def test_validation_error_renders_a_non_finite_input():
    app = _app_with_probe_routes()
    response = TestClient(app).post(
        "/characterize/validate", content=b'{"count": NaN, "flag": true}',
        headers={**_shell_auth(app), "Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["errors"][0]["input"] == "nan"


def test_validation_error_prunes_input_nested_past_the_recursion_limit():
    app = _app_with_probe_routes()
    depth = 1500
    response = TestClient(app).post(
        "/characterize/validate", content=("[" * depth + "]" * depth).encode(),
        headers={**_shell_auth(app), "Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["errors"]
    assert "...[nested value elided]" in response.text


# --------------------------------------------------------------------------- #
# app.state
# --------------------------------------------------------------------------- #


def test_assembly_sets_exactly_these_state_fields():
    from localm.inference.chat_pipeline import ChatPipeline
    from localm.plugins.engine import PluginManager
    from localm.jobmanager import JobManager

    app = create_app(None)
    assert set(app.state._state) == {
        "chat_pipeline", "csrf_secret", "jobs", "named_origins", "plugin_manager", "shell_token"}
    assert isinstance(app.state.chat_pipeline, ChatPipeline)
    assert isinstance(app.state.plugin_manager, PluginManager)
    assert isinstance(app.state.jobs, JobManager)
    for name in ("shell_token", "csrf_secret"):
        value = getattr(app.state, name)
        assert isinstance(value, str) and len(value) >= 43, name
    assert app.state.shell_token != app.state.csrf_secret

    second = create_app(None)
    assert second.state.shell_token != app.state.shell_token
    assert second.state.csrf_secret != app.state.csrf_secret


@pytest.mark.parametrize("bind_host, served", [
    (None, True), ("127.0.0.1", True), ("0.0.0.0", False), ("192.0.2.10", False),
], ids=["unset", "loopback", "wildcard", "lan"])
def test_docs_and_debug_stacks_follow_app_state_bind_host(bind_host, served):
    app = create_app(None)
    if bind_host is not None:
        app.state.bind_host = bind_host
        app.state.insecure_bind = True
    client = TestClient(app)
    for path in ("/openapi.json", "/docs", "/redoc", "/docs/swagger-ui.js", "/docs/swagger-ui.css"):
        response = client.get(path)
        if served:
            assert response.status_code == 200, path
        else:
            assert (response.status_code, response.json()) == (
                404, {"detail": "Not Found"}), path

    stacks = client.get("/debug/stacks", headers=_shell_auth(app))
    if served:
        assert stacks.status_code == 200
        assert set(stacks.json()) == {"pid", "loop_lag_s", "threads", "tasks", "executors",
                                      "executors_error"}
        assert client.get("/debug/stacks").status_code == 403
    else:
        assert (stacks.status_code, stacks.json()) == (404, {"detail": "Not Found"})


def test_open_mode_management_gate_reads_its_tokens_from_app_state():
    app = create_app(None)
    client = TestClient(app)

    def status(token):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return client.get("/api/plugins", headers=headers).status_code

    denied = client.get("/api/plugins")
    assert (denied.status_code, denied.json()) == (403, {
        "detail": "Open-mode management requires the localm GUI shell on this "
                  "machine, or an API key (run 'localm key generate')."})
    assert status("not-the-token") == 403
    assert status(app.state.shell_token) == 200

    app.state.instance_token = "characterization-instance-token"
    assert status("characterization-instance-token") == 200

    previous = app.state.shell_token
    app.state.shell_token = "characterization-replacement-token"
    assert status("characterization-replacement-token") == 200
    assert status(previous) == 403


def test_lifespan_runs_the_plugin_manager_startup_callbacks(monkeypatch):
    app = create_app(None)
    calls = []
    monkeypatch.setattr(app.state.plugin_manager, "run_startup_callbacks",
                        lambda: calls.append("startup"))
    with TestClient(app):
        assert calls == ["startup"]
        assert "gpu_coordination_token" not in app.state._state


# --------------------------------------------------------------------------- #
# Engine registration
# --------------------------------------------------------------------------- #


class _StubEngine:
    display_name = "characterization-model"
    loaded = True


def test_create_app_publishes_its_engine_and_a_later_call_resets_it(monkeypatch):
    from localm.inference import http_server as hs

    monkeypatch.setattr(hs, "_embedder_sem", object())
    monkeypatch.setattr(hs, "_last_active_model_name", "characterization-previous")
    engine = _StubEngine()
    try:
        app = create_app(engine)
        assert hs._embedder_sem is None
        assert hs._last_active_model_name is None
        assert hs._engine is engine
        assert hs._engines == {"characterization-model": engine}
        assert hs._engines_lru == ["characterization-model"]
        assert hs._default_model_name == "characterization-model"
        assert hs._active_model_name == "characterization-model"
        assert hs._inference_sem is not None
        assert hs._inference_sems == {"characterization-model": hs._inference_sem}
        assert set(hs._last_activity_per_model) == {"characterization-model"}
        assert TestClient(app).get("/health").json() == {
            "status": "ok", "model": "characterization-model", "loaded": True}
    finally:
        create_app(None)

    assert hs._engine is None
    assert hs._inference_sem is None
    assert hs._engines == {}
    assert hs._engines_lru == []
    assert hs._inference_sems == {}
    assert hs._last_activity_per_model == {}
    assert hs._default_model_name is None
    assert hs._active_model_name is None


# --------------------------------------------------------------------------- #
# Plugin-attach failure
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("breakage", ["attach-raises", "engine-import-fails"])
def test_plugin_attach_failure_keeps_the_kernel_serving(monkeypatch, caplog, breakage):
    if breakage == "attach-raises":
        def _broken_attach(app, engine):
            raise RuntimeError("characterization: plugin engine exploded")

        monkeypatch.setattr("localm.plugins.engine.attach_engine", _broken_attach)
        error_type = RuntimeError
        error = "characterization: plugin engine exploded"
    else:
        monkeypatch.setitem(sys.modules, "localm.plugins.engine", None)
        error_type = ModuleNotFoundError
        error = "import of localm.plugins.engine halted; None in sys.modules"
    caplog.set_level(logging.DEBUG, logger="localm")

    app = create_app(None)

    assert app.state.plugin_engine_error == error
    assert set(app.state._state) == {
        "chat_pipeline", "csrf_secret", "named_origins", "shell_token", "plugin_engine_error"}
    logged = [(r.levelno, r.getMessage(), r.exc_info[0] if r.exc_info else None)
              for r in caplog.records
              if r.name == "localm" or r.name.startswith("localm.")]
    assert (logging.WARNING, f"plugins unavailable: {error}", None) in logged
    assert (logging.ERROR, "plugin engine attach failed", error_type) in logged
    assert _route_table(app).keys() == _KERNEL_ROUTES.keys()
    with TestClient(app) as client:
        assert client.get("/v1/models").status_code == 200
