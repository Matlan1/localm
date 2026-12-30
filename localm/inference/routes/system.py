# SPDX-License-Identifier: AGPL-3.0-or-later
"""System routes: health, CA download, instance identity, and on-demand GUI mount.

The api_landing "/" route and all middleware are added by create_app's assembly
steps (localm.inference.app_assembly), not here. Reads the live
engine from the http_server module global, so a model swap is reflected here.
"""

from __future__ import annotations

import asyncio

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

import localm.inference.http_server as _hs
from localm import scopes


def register(app: FastAPI, ctx) -> None:
    _bearer_token = _hs._bearer_token
    mount_gui_surface = _hs.mount_gui_surface

    # ---------------------------------------------------------------- #
    #  Health                                                            #
    # ---------------------------------------------------------------- #

    @app.get("/health")
    async def health():
        if _hs._engine is None or not _hs._engine.loaded:
            from localm import config
            from localm.executor import get_plugin_executor
            try:
                checked = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(
                        get_plugin_executor(), _hs.load_registry_checked),
                    config.LOOP_READ_WAIT_S)
            except TimeoutError:
                checked = None
            if checked is not None:
                _hs.prune_removed_models(*checked)
        if _hs._engine is not None:
            return {
                "status": "ok",
                "model":  _hs._engine.display_name,
                "loaded": _hs._engine.loaded,
            }
        # No engine is warm. An eviction (unload_all_models) keeps the Engine in
        # _engines for a lazy reload, so resolve the unnamed model the way
        # get_engine does; a model being loaded is reported as loading; 503
        # only when there is nothing to recover and nothing loading.
        name = _hs._resolve_unnamed_model_name()
        if name and name in _hs._engines:
            return {"status": "ok", "model": name, "loaded": False}
        loading = _hs.loading_model_name()
        if loading:
            return {"status": "ok", "model": loading, "loaded": False, "loading": True}
        raise HTTPException(503, "No engine initialised")

    # ---------------------------------------------------------------- #
    #  Instance identity                                                 #
    # ---------------------------------------------------------------- #

    @app.get("/whoami", include_in_schema=False)
    async def whoami(request: Request):
        """Identity handshake for instance discovery: confirms this really is a
        localm server and which instance it is. Unauthenticated like /health;
        never returns the attach token, the pid or the project directory. Fields
        are set on app.state by the surface's advertise() wrapper (None before
        startup wiring, e.g. an app mounted standalone in tests).

        Discovery matches the project directory from the 0600 registry file; a
        sibling instance of this OS user reads it from the verified full
        ``/v1/instances/status``."""
        from localm import instances
        st = request.app.state
        said = instances.whoami_payload(
            instance_id=getattr(st, "instance_id", None),
            mode=getattr(st, "instance_mode", None),
        )
        if _hs.restart_waiting:
            said["restart_waiting"] = _hs.restart_waiting
        if _hs.restart_step:
            said["restart_step"] = _hs.restart_step
        return said

    # ---------------------------------------------------------------- #
    #  Surface management: on-demand GUI mount                           #
    # ---------------------------------------------------------------- #

    @app.post("/v1/surfaces/gui", include_in_schema=False)
    async def mount_gui(request: Request):
        """Mount the GUI surface on this running instance.

        An ``api``-mode instance (``localm serve``) serves only /v1; a later
        ``localm gui`` in the same dir calls this to add the GUI + coder live, in
        the one process and with no second model load, then opens it.

        OWNER-level: mounting the GUI exposes the coder agent (shell + file
        edits). Authorized by EITHER this instance's attach token (the local
        same-user secret in the 0600 ``run/`` file, which the attaching process
        reads) OR an API key granting ADMIN. Exempt from the same-origin guard;
        this token/key check is the gate. Idempotent: a full instance returns
        already_mounted. A mount that raises answers 500 with the exception's
        type and message in ``detail``, and logs it with its traceback."""
        from localm.auth import ct_equal
        presented = _bearer_token(request)
        st = request.app.state
        inst_token = getattr(st, "instance_token", None)
        # ct_equal, not compare_digest: the presented token is a caller-supplied,
        # latin-1 decoded header and may be non-ASCII.
        ok = ct_equal(presented, inst_token)
        if not ok and presented:
            # Fall back to an owner/ADMIN API key (protected mode).
            from localm.auth import any_key_configured, verify
            if any_key_configured():
                # Off the event loop: verify() can take the keystore's
                # cross-process lock.
                held = await run_in_threadpool(verify, presented)
                ok = held is not None and scopes.grants(held, scopes.ADMIN)
        if not ok:
            raise HTTPException(
                403, "Surface management requires this instance's attach token "
                "or an owner API key.")
        try:
            mounted = mount_gui_surface(request.app)
        except HTTPException:
            raise
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.exception("GUI mount failed")
            raise HTTPException(500, f"GUI mount failed: {type(e).__name__}: {e}") from e
        return {"status": "mounted" if mounted else "already_mounted",
                "mode": "full"}

    # ---------------------------------------------------------------- #
    #  Built-in TLS: CA download                                         #
    # ---------------------------------------------------------------- #

    @app.get("/localm-ca.crt", include_in_schema=False)
    async def localm_ca_cert():
        """Serve localm's local CA certificate, so a browser or phone can trust
        the built-in TLS. Public and unauthenticated; the CA private key never
        leaves ``<home>/tls``. 404 when this install has no CA (e.g. a loopback
        / plain-HTTP run that never generated one)."""
        from localm import tls
        from localm.config import home_dir
        ca = tls.ca_cert_path(home_dir())
        if not ca.is_file():
            raise HTTPException(404, "No localm CA on this server (TLS not enabled).")
        return Response(
            content=ca.read_bytes(),
            media_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": 'attachment; filename="localm-ca.crt"'},
        )
