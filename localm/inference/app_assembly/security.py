# SPDX-License-Identifier: AGPL-3.0-or-later
"""The kernel's security middleware: CORS, the origin / open-mode shell-token
gate, the keyless network-bind gate, the security response headers (an
enforcing CSP with a per-request nonce), the API-docs disclosure guard and the
Host header guard.

``create_app()`` adds them in that order. Each ``add_middleware`` wraps what was
added before it, so a request meets the Host guard first and CORS last, and a
refusal from the origin gate still passes out through the security headers.
Every local-trust decision here keys on ``app.state.bind_host`` (what the server
bound to), never ``request.client.host``: behind portmux every peer is
127.0.0.1."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import secrets
import socket
import time
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from localm.inference.app_assembly.api_pages import DOCS_FILES
from localm.inference.app_assembly.errors import error_body

import localm.inference.http_server as _hs
from localm.bindhost import (LOCAL_ORIGIN_PATTERN, host_header_name,
                             normalize_host_name)
from localm.inference import anthropic_protocol as _anthropic
from localm.inference import ollama_protocol as _ollama
from localm.inference import responses_protocol as _responses

_LOCAL_ORIGIN_RE = re.compile(rf"^{LOCAL_ORIGIN_PATTERN}$")


def simple_request_origin_allowed(request: Any) -> bool:
    """False for a browser request whose Origin is not this server itself, a
    local page (localhost or 127.0.0.1, any port) or a configured
    ``cors_origins`` entry. A request with no Origin (an SDK, curl) passes.

    For a route a browser can reach with a CORS "simple request" (a multipart
    upload), which no preflight gates."""
    origin = request.headers.get("origin")
    if not origin:
        return True
    if origin.split("://", 1)[-1] == request.headers.get("host", ""):
        return True
    if _LOCAL_ORIGIN_RE.match(origin):
        return True
    from localm.config import load_config
    configured = load_config().get("cors_origins")
    return configured == "*" or (isinstance(configured, list) and origin in configured)


OTHER_PAGE_HEADER = "X-Localm-Other-Page"
"""Set on a request that one localm passes on to another for a page that
:func:`other_page` names."""


def other_page(request: Any) -> bool:
    """True when no key is set and *request* comes from a web page that is neither
    this server's own (its Origin is the address the request was sent to) nor named in
    ``cors_origins``; ``"*"`` names none. Also True for a request passed on for such a
    page (:data:`OTHER_PAGE_HEADER`), with a key too. False without an Origin and for one
    that is no web address (a browser extension, a desktop app)."""
    if request.headers.get(OTHER_PAGE_HEADER):
        return True
    origin = request.headers.get("origin")
    if not origin or not _hs.request_is_open(request):
        return False
    scheme, _, address = origin.rpartition("://")
    if scheme.lower() not in ("", "http", "https", "file"):
        return False
    return (address != request.headers.get("host", "")
            and origin not in getattr(request.app.state, "named_origins", ()))


SHELL_REJECTED_HEADER = "X-Localm-Shell-Rejected"
"""Set on the open-mode gate's 403 when the presented shell or instance token
was missing or wrong, so the GUI can tell a rejected token from a route's own
403. The GUI reads it in static/app/init.js."""


def add_cors(app: FastAPI) -> Any:
    """Add CORSMiddleware for the "cors_origins" setting and return the setting,
    which the origin guard reuses so the config is read once per app."""
    # CORS: localhost-only by default. A wildcard here would let ANY website
    # the user visits call this API from browser JS and read the responses
    # (drive-by GPU use, response exfiltration, /v1/models/unload abuse).
    # Override with config "cors_origins": ["https://app.example"] or "*".
    from localm.config import load_config
    cors_cfg = load_config().get("cors_origins")
    cors_kwargs: dict
    if cors_cfg == "*":
        cors_kwargs = {"allow_origins": ["*"]}
    elif isinstance(cors_cfg, list) and cors_cfg:
        cors_kwargs = {"allow_origins": cors_cfg}
    else:
        cors_kwargs = {
            "allow_origin_regex": LOCAL_ORIGIN_PATTERN,
        }
    app.add_middleware(
        CORSMiddleware,
        allow_methods=["*"],
        allow_headers=["*"],
        **cors_kwargs,
    )
    return cors_cfg


def add_origin_guard(app: FastAPI, cors_cfg: Any) -> None:
    """Add the cross-origin refusal and the open-mode management gate.
    ``_CROSS_ORIGIN_OK`` stays a local of this function: tests read it out of
    ``_origin_guard``'s closure."""
    # CSRF / drive-by guard. The default CORS policy admits ANY localhost:PORT
    # origin, so without this a malicious local web page (a dev server, an npm
    # postinstall server) could drive state-changing endpoints from the user's
    # browser - mint a key, flip require_auth, install a plugin, load/unload the
    # model, browse the filesystem, read files via a plugin route like /api/rag,
    # or drive the coder via /api/coder - even keyless (open-mode scope collapse).
    # So every unsafe-method request must be same-origin (or a configured CORS
    # origin), EXCEPT the OpenAI-compatible inference API, left cross-origin
    # callable for local apps. Allowlist-by-default means a new plugin route is
    # protected the moment it is added. Non-browser clients (CLI / SDK) send no
    # Origin; "cors_origins": "*" opts out entirely.
    _UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
    # Every entry below is a full route path, matched by exact equality: a
    # route under one of these paths is not exempt by inheritance, and
    # exempting a new sibling route is a deliberate addition here. Keep in sync
    # with _BESPOKE_GATED_ROUTES. See test_every_kernel_route_is_gated_or_explicitly_allowlisted.
    _CROSS_ORIGIN_OK = (
        "/v1/chat/completions", "/v1/completions", "/v1/embeddings",
        "/v1/rerank",
        # OpenAI-compatible media routes mounted by the voice, tts and image
        # plugins.
        "/v1/audio/transcriptions", "/v1/audio/speech", "/v1/images/generations",
        # Surface management (phase 5 on-demand GUI mount) is driven by a local
        # process (the attaching `localm gui`), not the browser shell: no Origin,
        # no shell_token. The route does its OWN strict auth (this instance's
        # attach token, or an owner API key) - that, not the same-origin gate, is
        # the real credential, so it is exempt. A cross-origin page still cannot
        # set Authorization without a secret it cannot read, so no CSRF surface.
        # Also listed in _BESPOKE_GATED_ROUTES - keep both in sync.
        # See test_every_kernel_route_is_gated_or_explicitly_allowlisted.
        "/v1/surfaces/gui",
        # Multi-instance GPU coordination (localm.gpu_registry): a SIBLING localm
        # instance calls these loopback-only, like surface-management above - no
        # Origin, no shell_token (different process). The unload route and the
        # status POST honour a request only when the named requester confirms it
        # sent it (never the API key/shell token), the status GET is redacted
        # without this instance's attach token or a models:read key, and all of
        # them answer only on an instance that coordinates and is bound to
        # loopback, so the same-origin gate is exempt for the same reason.
        # Also listed in _BESPOKE_GATED_ROUTES - keep both in sync.
        # See test_every_kernel_route_is_gated_or_explicitly_allowlisted.
        "/v1/instances/cooperate-unload",
        "/v1/instances/vouch",
        "/v1/instances/status",
    )
    # The Ollama-native counterparts of the entries above, matched by exact path
    # (see localm.inference.ollama_protocol): inference POSTs and /api/show here,
    # the read-only GETs in _OLLAMA_OPEN_MODE_GETS below.
    _OLLAMA_CROSS_ORIGIN_OK = _ollama.CROSS_ORIGIN_OK_PATHS
    # The Anthropic Messages routes, matched by exact path so a later route under
    # /v1/messages/ is not exempt by inheritance.
    _ANTHROPIC_CROSS_ORIGIN_OK = _anthropic.CROSS_ORIGIN_OK_PATHS
    # The OpenAI Responses route, matched by exact path so a later route under
    # /v1/responses/ is not exempt by inheritance.
    _RESPONSES_CROSS_ORIGIN_OK = _responses.CROSS_ORIGIN_OK_PATHS
    _OLLAMA_OPEN_MODE_GETS = _ollama.OPEN_MODE_GET_PATHS

    _cors_allowlist = frozenset(cors_cfg) if isinstance(cors_cfg, list) else frozenset()
    _cors_wildcard = cors_cfg == "*"
    app.state.named_origins = _cors_allowlist

    # CWE-200: a short list of UNAUTHENTICATED GETs that disclose host
    # detail and, unlike the /api,/v1 metadata reads below, have NO route-level
    # auth to fall back on. The default CORS policy hands an ACAO to any
    # http(s)://localhost:PORT origin, so without an explicit refusal a drive-by
    # local page could read them cross-origin: /whoami discloses this instance's
    # id, version and mode, and /debug/stacks leaks thread stacks. They sit
    # OUTSIDE the /api,/v1 metadata-GET gate, so they are refused here instead - cross-origin, in EVERY mode (they are unauthenticated in
    # protected mode too, so an open-mode-only refusal would miss them).
    _CROSS_ORIGIN_GET_REFUSED = ("/whoami", "/debug/stacks", "/metrics")

    # Same refusal, matched by PREFIX rather than exact path. /api/fs/* is the
    # host filesystem browser: it enumerates the user's disk, which is host
    # detail of exactly the kind above, and it is a GET, so it is exempt from
    # both the CSRF gate (unsafe methods only) and the open-mode shell-token
    # gate. The generic /api,/v1 metadata-GET gate below does cover it, but only
    # inside the `not any_key_configured()` branch - so in PROTECTED mode a
    # cookie-authenticated cross-origin GET would execute. SameSite=strict does
    # not close it either: "site" ignores port, so any other page on a loopback
    # port is same-site, which is the precise actor the comment above at the
    # _cross_origin_refused definition names. Refused in EVERY mode instead.
    _CROSS_ORIGIN_GET_REFUSED_PREFIXES = ("/api/fs/",)
    # Sensitive GETs that sit OUTSIDE the /api,/v1 prefixes the open-mode
    # shell-token gate below keys on, and so are not covered by it.
    # /debug/stacks' own Depends(require_fs_host) is a TAUTOLOGY in keyless mode
    # - effective_fs_access returns "host" for everyone when no key is
    # configured - so without this list it is reachable with no credential at
    # all. Listing it here routes it through the same shell-token + cross-origin
    # check as a management read, which is what makes its fs-host gate mean
    # something. /whoami is NOT here: it is the endpoint the GUI
    # shell calls to discover whether it needs a key at all, so requiring the
    # token to read it would be circular. Its disclosure is handled by the
    # cross-origin refusal above and is a separate, narrower surface.
    # NOTE: enforced only on a LOOPBACK bind - see the comment at token_gated_get
    # below for why answering 403 off loopback would open a new oracle.
    _SHELL_TOKEN_GETS = ("/debug/stacks", "/metrics")

    def _metrics_off(request) -> bool:
        """True for /metrics on an app that did not register it, where the
        path is just an unknown one and must be treated like any other."""
        return (request.url.path == "/metrics"
                and not getattr(request.app.state, "metrics_enabled", False))

    def _cross_origin_refused(request) -> bool:
        """True when this request carries an Origin header that is neither
        same-origin nor CORS-allow-listed. Shared by the CSRF check (unsafe
        methods) and the open-mode shell-token gate: the default
        CORS policy lets any http(s)://localhost:PORT / 127.0.0.1:PORT origin
        READ a matching response, so a hostile local page can steal the shell
        token from a plain cross-origin ``GET /`` and replay it - token
        possession alone does not prove the caller IS the loopback GUI shell.
        "cors_origins": "*" opts OUT of this specific check, same
        as it already did for the CSRF check; it does not waive the shell-token
        requirement itself."""
        if _cors_wildcard:
            return False
        origin = request.headers.get("origin")
        if not origin:
            return False
        allowlisted = origin in _cors_allowlist
        host = request.headers.get("host", "")
        same_origin = origin.split("://", 1)[-1] == host
        return not (same_origin or allowlisted)

    @app.middleware("http")
    async def _origin_guard(request, call_next):
        _path = request.url.path
        # Cross-origin refusal (every mode): every state-changing method (CSRF),
        # plus the sensitive GETs in _CROSS_ORIGIN_GET_REFUSED (exact) and
        # _CROSS_ORIGIN_GET_REFUSED_PREFIXES (prefix) - host-detail disclosure,
        # All are subject to the same same-origin / CORS-allowlist
        # check.
        if ((request.method in _UNSAFE_METHODS
             or (request.method == "GET"
                 and ((_path in _CROSS_ORIGIN_GET_REFUSED
                       and not _metrics_off(request))
                      or _path.startswith(_CROSS_ORIGIN_GET_REFUSED_PREFIXES))))
                and _path not in _CROSS_ORIGIN_OK
                and _path not in _OLLAMA_CROSS_ORIGIN_OK
                and _path not in _ANTHROPIC_CROSS_ORIGIN_OK
                and _path not in _RESPONSES_CROSS_ORIGIN_OK):
            if _cross_origin_refused(request):
                _hs._note_refusal(request.scope, "cross-origin request")
                return JSONResponse(
                    status_code=403,
                    content=error_body(_path, 403, "Cross-origin request refused "
                                       "(only same-origin requests or a configured "
                                       "'cors_origins' may use this endpoint)."),
                )
            # Open-mode management gate. With no key configured, management
            # routes still require the per-process shell token (injected into the
            # loopback GUI shell), so a no-Origin local client (curl, a script)
            # can no longer mint a key, flip config, install a plugin, load a
            # model, or browse the filesystem unauthenticated. Protected mode (a
            # key exists) is bearer-auth'd on the route. The token is required even
            # for an allowlisted CORS origin: an Origin header is forgeable, so
            # it is not a management credential - a configured external origin must
            # use an API key for state changes.
        is_unsafe = request.method in _UNSAFE_METHODS
        # A _SHELL_TOKEN_GETS path is token-gated only where it is actually
        # SERVED. /debug/stacks 404s off a loopback bind, and returning 403
        # there instead would tell an unauthenticated NETWORK
        # caller that the endpoint exists - a brand new existence oracle opened
        # in the middle of closing a disclosure, since an unknown path under
        # /debug/ 404s. So off loopback, fall through to the handler's own 404.
        # The handler does the loopback check before computing anything, so
        # nothing is spent serving it.
        token_gated_get = (
            request.method == "GET"
            and request.url.path in _SHELL_TOKEN_GETS
            and not _metrics_off(request)
            and _hs._is_loopback_host(
                getattr(request.app.state, "bind_host", "127.0.0.1")))
        is_metadata_get = token_gated_get or (
            request.method == "GET"
            and (request.url.path.startswith("/api/")
                 or request.url.path.startswith("/v1/"))
            and request.url.path != "/api/session"
            and not request.url.path.startswith("/v1/models")
            and request.url.path not in _OLLAMA_OPEN_MODE_GETS
        )
        if ((is_unsafe or is_metadata_get)
                and request.url.path not in _CROSS_ORIGIN_OK
                and request.url.path not in _OLLAMA_CROSS_ORIGIN_OK
                and request.url.path not in _ANTHROPIC_CROSS_ORIGIN_OK
                and request.url.path not in _RESPONSES_CROSS_ORIGIN_OK):
            from localm.auth import (any_key_configured, ct_equal,
                                     require_auth_enabled)
            if not any_key_configured() and not require_auth_enabled():
                token = getattr(request.app.state, "shell_token", None)
                # A keyless LOCAL process (`localm status`, the MCP
                # server_activity tool) has no way to obtain shell_token - it is
                # per-process, never persisted, and only ever injected into the
                # browser-served SPA. It DOES already have this instance's own
                # attach token (instances.py's per-instance registry file,
                # 0600/owner-only, read via instances.attach_target/snapshot) -
                # the exact credential /v1/surfaces/gui's mount_gui route
                # already accepts for the same "local process, not a browser"
                # distinction. Accepting it here too turns keyless CLI/MCP
                # activity reads on, without touching what a browser can do:
                # a browser has no filesystem access to the registry file and
                # so can never present this token, unlike shell_token (which
                # DOES reach the browser and needs the cross-origin check
                # below as its own defence).
                #
                # This gate covers every open-mode management route (minting a
                # key, changing config, unloading a model), not just activity -
                # so accepting inst_token here is NOT scoped to /api/activity,
                # it authorizes all of them. That is not an escalation: the
                # PRINCIPAL, not the credential, is what decides this. Anything
                # that can read a 0600 file under the user's own home IS that
                # OS user, and that user can already read the keystore, the
                # config file, and the models directory directly on disk - the
                # token grants a local process nothing it did not already have
                # by other means.
                inst_token = getattr(request.app.state, "instance_token", None)
                presented = _hs._bearer_token(request)
                token_ok = ct_equal(presented, token) or (
                    bool(inst_token) and ct_equal(presented, inst_token))
                # An unsafe-method request already passed the
                # same-origin check above (or is exempt as _CROSS_ORIGIN_OK,
                # which never reaches here); a metadata GET never went through
                # that block at all, so it must pass the identical check here -
                # otherwise a token stolen via CORS (the default policy trusts
                # every localhost:PORT origin to READ a response) is directly
                # replayable cross-origin against every /api/*, /v1/* read.
                # Applies uniformly to both token kinds: a real CLI/MCP client
                # never sends an Origin header at all (that is a browser-only
                # header), so this costs the legitimate case nothing, and it is
                # defence-in-depth against a caller that somehow obtained the
                # (never-served) instance token some other way.
                cross_origin = is_metadata_get and _cross_origin_refused(request)
                if not token_ok or cross_origin:
                    _hs._note_refusal(
                        request.scope,
                        "open-mode management without the shell token"
                        if not token_ok else
                        "open-mode management read from another origin")
                    return JSONResponse(
                        status_code=403,
                        content=error_body(
                            request.url.path, 403,
                            "Open-mode management requires the localm GUI shell "
                            "on this machine, or an API key (run 'localm key "
                            "generate')."),
                        headers=({SHELL_REJECTED_HEADER: "1"}
                                 if not token_ok else None),
                    )
        return await call_next(request)


def add_keyless_network_gate(app: FastAPI) -> None:
    """Refuse every request with 401 while no API key is configured on a server
    that ``_hs.network_bind_needs_key`` says must hold one (bound past loopback,
    started without ``--insecure``). The startup bind guard applies the same
    rule once; this applies it to every request, so removing the last key while
    the server runs does not open it to the network.

    Exempt: ``/health`` and ``/whoami`` (unauthenticated in protected mode too),
    and a request presenting this instance's attach token
    (``app.state.instance_token``, a 0600 file only the local OS user can read).
    The check re-reads ``any_key_configured()`` per request, so setting a key
    lifts it without a restart. The first refusal per app is logged at WARNING."""
    _EXEMPT = frozenset({"/health", "/whoami"})

    @app.middleware("http")
    async def _keyless_network_gate(request, call_next):
        st = request.app.state
        if request.url.path in _EXEMPT or not _hs.network_bind_needs_key(request.app):
            return await call_next(request)
        from localm.auth import any_key_configured, ct_equal
        if any_key_configured():
            return await call_next(request)
        inst_token = getattr(st, "instance_token", None)
        if inst_token and ct_equal(_hs._bearer_token(request), inst_token):
            return await call_next(request)
        if not getattr(st, "keyless_network_refusal_logged", False):
            st.keyless_network_refusal_logged = True
            from localm.debuglog import logger as _klog
            _klog.warning(
                "no API key is configured while bound to %s: refusing requests "
                "until a key is set", getattr(st, "bind_host", "?"))
        _hs._note_refusal(request.scope,
                          "no API key is configured on a network bind")
        return JSONResponse(status_code=401,
                            content=error_body(request.url.path, 401,
                                               _hs.KEYLESS_NETWORK_DETAIL))


def canvas_navigation_allowed() -> bool:
    """True when the ``canvas_allow_navigation`` setting is exactly True."""
    from localm.config import load_config
    return load_config().get("canvas_allow_navigation") is True


def add_security_headers(app: FastAPI) -> None:
    """Add nosniff, the CSP with this request's nonce, and cross-origin isolation."""
    # Security response headers. The user-content render path is XSS-safe via
    # DOMPurify; this is the Content-Security-Policy backstop behind it on the
    # GUI shell. nosniff is enforced everywhere (blocks MIME-sniff into
    # executable HTML), and the CSP is ENFORCING, not report-only.
    #
    # script-src carries a PER-REQUEST nonce rather than 'unsafe-inline', so the
    # shell's own inline scripts run and an injected one cannot. Adding
    # 'unsafe-inline' alongside would have no effect: a policy containing a nonce
    # makes browsers IGNORE 'unsafe-inline' entirely.
    #
    # style-src keeps 'unsafe-inline', and the NONCE CANNOT REPLACE IT: CSP3's
    # "is element nonceable" algorithm covers <script>, <style> and <link>
    # ELEMENTS only, while an inline style ATTRIBUTE is reachable only by
    # 'unsafe-inline' or by 'unsafe-hashes' plus a hash per distinct attribute
    # value. index.html relies on such attributes, most of them display:none on
    # elements that must start hidden; under style-src 'self' they stop applying
    # and those elements paint. Unaffected either way: KaTeX styles via CSSOM,
    # which CSP does not govern, as do the app's own el.style.x = y writes. The
    # cost is bounded: DOMPurify passes a model-authored style ATTRIBUTE through,
    # so a reply can restyle its own subtree. That is presentation, not
    # execution, and img-src/connect-src still deny the CSS url() exfiltration
    # path.
    #
    # form-action 'none' because NOTHING in this GUI submits a form - there is
    # not one <form> element in static/, and every mutation goes through fetch().
    # It is not covered by default-src: form-action is a NAVIGATION directive
    # with no fallback, so omitting it allows submission ANYWHERE. DOMPurify's
    # default ALLOWED_TAGS includes <form>, so a model reply rendering
    # <form action="https://elsewhere/" method="post"><input ...> survives
    # sanitisation and its action resolves to that remote origin, with no script
    # involved - neither DOMPurify nor the script-src nonce is in that path.
    # 'none' rather than 'self', since there is no legitimate same-origin
    # submission either, which also closes the same-origin CSRF shape against
    # localm's own /api.
    #
    # NO CDN ORIGIN IS LISTED, AND NOTHING NEEDS ONE. The tts plugin's Kokoro
    # bundle pulls the onnxruntime-web backend with a dynamic import()
    # (ort-wasm-simd-threaded.asyncify.mjs), and a dynamic import is a MODULE SCRIPT,
    # so it is governed by script-src rather than connect-src. That runtime is
    # vendored and served from 'self'
    # (localm/plugins/builtin/tts/static/vendor/onnxruntime/, pointed at by the
    # plugin's own wasm_paths default). A TTS load error means the vendored
    # runtime did not resolve; widening the policy hides that fault rather than
    # fixing it.
    #
    # The 'wasm-unsafe-eval' token is REQUIRED and is a SECOND, INDEPENDENT
    # block: allowing an origin only gets the backend DOWNLOADED, while
    # compiling ANY WebAssembly needs its own grant, and onnxruntime-web is
    # WebAssembly on BOTH its wasm and webgpu paths, so without this no backend
    # can start at all. That token is the narrow CSP3 source for exactly this
    # case: it permits WebAssembly compilation only, and does NOT permit dynamic
    # evaluation of JavaScript, so it is strictly tighter than the broader token
    # a browser error text names.
    #
    # `blob:` in script-src is REQUIRED once the page is cross-origin isolated.
    # Isolation gives onnxruntime-web SharedArrayBuffer, so it switches to its
    # THREADED build, which loads its worker as a blob: module, and the load
    # otherwise dies with
    #     no available backend found. ERR: [wasm] TypeError: Failed to fetch
    #     dynamically imported module: blob:http://.../<uuid>
    # `worker-src 'self' blob:` is NOT sufficient for it: the dynamic import of
    # the blob module is governed by script-src. A blob: URL can only be minted
    # by same-origin script that is already executing, so this gives an INJECTED
    # script no new way in - the nonce still gates what may execute at all.
    _CSP_PREFIX = ("default-src 'self'; "
                   "script-src 'self' blob: 'wasm-unsafe-eval' 'nonce-")
    _CSP_SUFFIX = (
        "'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self' data:; "
        # blob: here for the same reason it is in img-src/script-src/worker-src:
        # the GUI mints these with its OWN URL.createObjectURL and then reads
        # them back (fetch for "send to chat" / "copy image", and the <video>
        # and <audio> players). A blob: URL is same-origin-scoped and cannot be
        # pointed at a remote origin, so this grants no exfiltration path -
        # connect-src still names every third-party origin explicitly.
        #
        # media-src MUST be spelled out. Without it, media falls back to
        # default-src 'self', which has no blob:, and the failure is SILENT:
        # assigning a blocked src fires an error EVENT on the element rather
        # than throwing, so a try/catch around it cannot see it and the player
        # just sits there dead. That is how this survived unnoticed.
        # huggingface.co / *.hf.co are the MODEL weights (chat models are
        # server-side, but the tts plugin fetches Kokoro's ~86 MB ONNX in the
        # browser and caches it there). The onnxruntime RUNTIME is vendored and
        # same-origin, so no CDN origin belongs here either.
        "connect-src 'self' blob: https://huggingface.co https://*.hf.co@DOOR@; "
        "media-src 'self' blob:; "
        "worker-src 'self' blob:; "
    )
    # The artifact canvas is the GUI's only frame and loads from srcdoc, which
    # frame-src does not govern; 'none' refuses every navigation of that frame
    # to a URL. See test_csp_frame_src_refuses_every_url.
    _CSP_FRAME_SRC_DEFAULT = "frame-src 'none'; "
    # canvas_allow_navigation on: the frame may load any http(s) page.
    _CSP_FRAME_SRC_NAVIGATE = "frame-src http: https:; "
    _CSP_TAIL = (
        "object-src 'none'; "
        "base-uri 'none'; "
        # See the form-action note above: a NAVIGATION directive, no default-src
        # fallback, so leaving it out allowed a sanitiser-surviving model-authored
        # <form> to post off-box. Nothing in the GUI submits a form.
        "form-action 'none'; "
        "frame-ancestors 'none'"
    )

    @app.middleware("http")
    async def _security_headers(request, call_next):
        # The nonce is minted BEFORE call_next, not after, because the shell
        # route has to stamp this exact value onto its inline <script> tags while
        # it builds the body - so the value must already exist when the handler
        # runs. Setting the header afterwards from a value the handler never saw
        # would ship a nonce matching nothing and white-screen the GUI.
        nonce = secrets.token_urlsafe(16)
        request.state.csp_nonce = nonce
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        # The page asks the second local port for its token (localm/local_door.py).
        port = getattr(getattr(request.app.state, "local_door", None), "port", None)
        door = f" http://127.0.0.1:{port}" if port else ""
        frame_src = _CSP_FRAME_SRC_DEFAULT
        if (resp.headers.get("content-type", "").startswith("text/html")
                and canvas_navigation_allowed()):
            frame_src = _CSP_FRAME_SRC_NAVIGATE
        resp.headers.setdefault(
            "Content-Security-Policy",
            _CSP_PREFIX + nonce + _CSP_SUFFIX.replace("@DOOR@", door)
            + frame_src + _CSP_TAIL)
        # CROSS-ORIGIN ISOLATION, so onnxruntime-web can use more than one
        # thread. Without both of these the document is not isolated,
        # SharedArrayBuffer is unavailable, and onnxruntime falls back to
        # numThreads=1, which makes neural TTS synthesis slower than playback so
        # a long reply stutters.
        #
        # 'credentialless' rather than 'require-corp': require-corp demands a CORP
        # header on EVERY cross-origin subresource, which we do not control for
        # huggingface.co or the onnx CDN. credentialless instead sends those
        # requests WITHOUT credentials, which is both sufficient for isolation and
        # correct here - none of localm's cross-origin fetches are authenticated,
        # they are public model and library downloads.
        resp.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        resp.headers.setdefault("Cross-Origin-Embedder-Policy", "credentialless")
        return resp


def add_docs_loopback_gate(app: FastAPI) -> None:
    """Serve /docs, /redoc and /openapi.json only on a loopback bind."""
    # API-surface disclosure guard. The API docs (/docs, /redoc,
    # /openapi.json) enumerate every route + schema. Fine on a loopback bind, but
    # on a NETWORK bind it hands an unauthenticated remote a full attack-surface
    # map (every endpoint stays scope-gated, so no access is granted, but it is
    # needless disclosure). Serve docs only on a loopback bind, keyed on the
    # CONFIGURED bind host (never the peer - portmux makes the peer always look
    # loopback). 404 not 403, so they simply do not exist off-loopback. bind_host
    # unset in tests / standalone mount -> default loopback -> docs stay available.
    _DOCS_PATHS = frozenset(
        {"/openapi.json", "/docs", "/redoc", *DOCS_FILES})

    @app.middleware("http")
    async def _docs_loopback_only(request, call_next):
        if request.url.path in _DOCS_PATHS:
            host = getattr(request.app.state, "bind_host", "127.0.0.1")
            if not _hs._is_loopback_host(host):
                _hs._note_refusal(request.scope,
                                  "API docs are served on a loopback bind only")
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
        return await call_next(request)


HOST_REFUSED_DETAIL = (
    "Host not allowed: this request has no usable Host header, and this server "
    "answers only to its own names and addresses.")

HOST_POLICY_REFRESH_SECONDS = 30.0


def host_refused_detail(name: Optional[str]) -> str:
    """The refusal message for a request for *name* (None: missing or
    malformed ``Host``), naming the setting and the environment variable that
    would accept it."""
    if name is None:
        return HOST_REFUSED_DETAIL
    return (f"Host not allowed: {name!r} is not one of this server's names. To "
            f"accept it (a reverse proxy, your own DNS name, or a container using "
            f"host.docker.internal), add {name} to the 'allowed_hosts' setting or "
            f"set LOCALM_ALLOWED_HOSTS={name}, then restart localm.")


_log = logging.getLogger("localm.security")

_monotonic = time.monotonic


def _ip_literal(name: str):
    try:
        return ipaddress.ip_address(name)
    except ValueError:
        return None


def _is_loopback_name(name: str) -> bool:
    """True for ``localhost``, a ``*.localhost`` name, or a loopback address."""
    if name == "localhost" or name.endswith(".localhost"):
        return True
    ip = _ip_literal(name)
    return bool(ip is not None and ip.is_loopback)


def _cert_dns_names(certfile: Optional[str]) -> set[str]:
    """The DNS SANs of the PEM certificate at *certfile*, lowercased. Empty when
    *certfile* is unset; an unreadable certificate is logged at WARNING and
    contributes no names."""
    if not certfile:
        return set()
    from pathlib import Path

    from cryptography import x509

    from localm import tls
    try:
        cert = x509.load_pem_x509_certificate(Path(certfile).read_bytes())
        hosts, _ips = tls._cert_sans(cert)
    except (OSError, ValueError) as exc:
        _log.warning("Host check: could not read the certificate names from %s: %s",
                     certfile, exc)
        return set()
    return {h.strip().lower().rstrip(".") for h in hosts if h and h.strip()}


def own_host_names(certfile: Optional[str] = None, refresh: bool = False) -> set[str]:
    """This machine's own DNS names: its hostname (short and fully qualified),
    ``<hostname>.local``, the mDNS name, the Tailscale names, and the DNS names
    in the certificate at *certfile*. *refresh* re-runs ``tailscale status``
    first instead of using the process's memoized answer. May block on name
    lookups."""
    from localm import netname
    if refresh:
        netname.tailscale_status(refresh=True)
    names: set[str] = {"localhost"}
    for lookup in (socket.gethostname, socket.getfqdn):
        try:
            found = lookup()
        except OSError:
            found = ""
        found = (found or "").strip().lower().rstrip(".")
        if found:
            names.add(found)
            names.add(found.split(".")[0])
    names.update(netname.cert_hostnames())
    names.update(_cert_dns_names(certfile))
    return {n for n in names if n}


ALLOWED_HOSTS_ENV = "LOCALM_ALLOWED_HOSTS"


def _allowed_host_entries(raw, source: str) -> tuple[set[str], bool]:
    """``(names, any_host)`` from one ``allowed_hosts`` value (a list, or a
    comma-separated string, or ``"*"``). Entries that are not host names, and a
    value of any other type, are logged at WARNING naming *source* and ignored."""
    if raw is None:
        return set(), False
    if isinstance(raw, str):
        if raw.strip() == "*":
            return set(), True
        entries = [p for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        entries = list(raw)
    else:
        _log.warning("Host check: ignoring %s: expected a list of host names, got %r",
                     source, raw)
        return set(), False
    names: set[str] = set()
    for entry in entries:
        if isinstance(entry, str) and entry.strip() == "*":
            return set(), True
        norm = normalize_host_name(entry) if isinstance(entry, str) else None
        if norm:
            names.add(norm)
        else:
            _log.warning("Host check: ignoring %r in %s: not a host name or address",
                         entry, source)
    return names, False


def configured_allowed_hosts() -> tuple[frozenset[str], bool]:
    """``(names, any_host)`` from the ``allowed_hosts`` setting and the
    ``LOCALM_ALLOWED_HOSTS`` environment variable (comma-separated), combined:
    the normalised names, and True when either is ``"*"``."""
    import os

    from localm.config import load_config
    names, any_host = _allowed_host_entries(
        load_config().get("allowed_hosts"), "the allowed_hosts setting")
    env_names, env_any = _allowed_host_entries(
        os.environ.get(ALLOWED_HOSTS_ENV), ALLOWED_HOSTS_ENV)
    return frozenset(names | env_names), any_host or env_any


class HostPolicy:
    """The names a ``Host`` that is neither loopback nor a network-bind IP
    literal may carry on one app: exact names, one-label wildcard suffixes
    (``*.example.com`` matches ``a.example.com``), or any host."""

    def __init__(self, names: frozenset[str], wildcards: frozenset[str],
                 any_host: bool) -> None:
        self.names = names
        self.wildcards = wildcards
        self.any_host = any_host

    def allows(self, name: str) -> bool:
        if self.any_host or name in self.names:
            return True
        head, _, rest = name.partition(".")
        return bool(head and rest) and rest in self.wildcards


def build_host_policy(bind_host: str, certfile: Optional[str],
                      refresh: bool = False) -> HostPolicy:
    """The policy for an app bound to *bind_host*: the ``allowed_hosts``
    setting, plus on a network bind this machine's own names (see
    :func:`own_host_names`, which *refresh* is passed to) and *bind_host*
    itself."""
    configured, any_host = configured_allowed_hosts()
    names = set(configured)
    if not _hs._is_loopback_host(bind_host):
        names.update(own_host_names(certfile, refresh=refresh))
        norm = normalize_host_name(bind_host)
        if norm:
            names.add(norm)
    wildcards = frozenset(n[2:] for n in names if n.startswith("*.") and len(n) > 2)
    return HostPolicy(frozenset(n for n in names if not n.startswith("*.")),
                      wildcards, any_host)


class HostHeaderGuard:
    """Refuse an HTTP or WebSocket request whose ``Host`` header names a host
    this server does not answer to, before any other middleware or route.

    Enforced only when ``app.state.host_header_guard`` is true (``run_advertised``
    sets it). Accepted: ``localhost``, ``*.localhost`` and loopback addresses on
    every bind; on a network bind (``app.state.bind_host`` not loopback) also any
    IP literal, this machine's own names and the certificate's names; on every
    bind the ``allowed_hosts`` setting and ``LOCALM_ALLOWED_HOSTS``. The port
    is not compared. Refused: anything else, and a missing, empty, repeated or
    malformed ``Host``. HTTP gets a 400 JSON reply carrying
    :func:`host_refused_detail` under both ``detail`` and ``error`` (the Ollama
    shape), a WebSocket a close before accept (code 1008, which uvicorn answers
    as HTTP 403).

    The policy is built in a worker thread the first time a name needs it and
    kept on ``app.state.host_policy``. A name the kept policy refuses rebuilds
    it, re-reading the settings and ``tailscale status``, when it is at least
    ``HOST_POLICY_REFRESH_SECONDS`` old. One build runs at a time per app
    (``app.state.host_policy_lock``); a request waiting on it uses the policy
    that build produced. The first refusal per app is logged at WARNING, later
    ones at DEBUG."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        st = scope["app"].state
        if not getattr(st, "host_header_guard", False):
            await self.app(scope, receive, send)
            return
        values = [v for k, v in scope.get("headers") or () if k == b"host"]
        name = (host_header_name(values[0].decode("latin-1"))
                if len(values) == 1 else None)
        if name is not None and await self._allowed(st, name):
            await self.app(scope, receive, send)
            return
        self._log_refusal(st, name)
        _hs._note_refusal(scope, "Host header not allowed")
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        detail = host_refused_detail(name)
        resp = JSONResponse(status_code=400, content={"detail": detail, "error": detail},
                            headers={"X-Content-Type-Options": "nosniff",
                                     "Cache-Control": "no-store"})
        await resp(scope, receive, send)

    @staticmethod
    async def _allowed(st, name: str) -> bool:
        if _is_loopback_name(name):
            return True
        bind_host = getattr(st, "bind_host", "127.0.0.1")
        if not _hs._is_loopback_host(bind_host) and _ip_literal(name) is not None:
            return True
        kept = getattr(st, "host_policy", None)
        if kept is not None:
            if kept[0].allows(name):
                return True
            if _monotonic() - kept[1] < HOST_POLICY_REFRESH_SECONDS:
                return False
        lock = getattr(st, "host_policy_lock", None)
        if lock is None:
            lock = st.host_policy_lock = asyncio.Lock()
        async with lock:
            current = getattr(st, "host_policy", None)
            if current is None or current is kept:
                import anyio
                policy = await anyio.to_thread.run_sync(
                    build_host_policy, bind_host, getattr(st, "tls_certfile", None),
                    kept is not None)
                current = st.host_policy = (policy, _monotonic())
        return current[0].allows(name)

    @staticmethod
    def _log_refusal(st, name: Optional[str]) -> None:
        shown = repr(name) if name is not None else "a missing or malformed Host header"
        if getattr(st, "host_refusal_logged", False):
            _log.debug("refused a request for host %s", shown)
            return
        st.host_refusal_logged = True
        _log.warning("refused a request for host %s: not a name of this server "
                     "(add it to allowed_hosts or LOCALM_ALLOWED_HOSTS to accept it)",
                     shown)


def add_host_header_guard(app: FastAPI) -> None:
    """Add :class:`HostHeaderGuard`."""
    app.add_middleware(HostHeaderGuard)
