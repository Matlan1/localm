# SPDX-License-Identifier: AGPL-3.0-or-later
"""Text-to-speech plugin: Kokoro neural voices, rendered entirely in the browser.

The actual synthesis happens client-side (``static/tts.js`` loads Kokoro through
the vendored ``kokoro-js`` and caches the model in the browser), so this server
module only serves the plugin's static assets and reports the resolved
engine/voice config. Nothing is written to disk, so privacy mode stays
trace-free with no extra gating.

Routes (mounted by the engine, auto-scoped to the ``tts`` capability):
  GET /api/tts/status   - is the plugin usable / which engine
  GET /api/tts/config   - resolved {engine, model, device, dtype, voice, speed,
                          library, wasm_paths, net_mode}
  POST /v1/audio/speech - server-side speech from a text-to-speech GGUF
                          (``speech_route.py``), separate from the browser voices

Config resolution mirrors the media plugins' template+override idea: the shipped
defaults live in the tracked ``tts.example.json`` template, and the user's
non-tracked overrides under ``config["plugins"]["tts"]`` win over them. The
default model id lives ONLY in the template, never hard-coded in this module.

WRITING those overrides is NOT here: the settings surface is GET/POST
``/v1/tts/config`` in ``localm.inference.routes.config`` (validated by
``settings_schema.validate_tts_block``, mirroring the per-plugin media config).
Routes mounted here are auto-scoped to the ``tts`` capability, so changing a
setting costs ``config:write`` rather than a plain "may use text-to-speech" key.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from localm.debuglog import logger
from localm.plugins.builtin.tts import speech_route as _speech_route
from localm.plugins.builtin.tts.settings import defaults as _defaults

_router = APIRouter()
_host = None


def _resolved(all_keys: bool = True) -> dict:
    """Template defaults overlaid with the user's non-tracked overrides in
    ``config["plugins"]["tts"]`` (set None to fall back to a default). Without
    *all_keys*, only the overrides a ``TTS_FIELDS`` field describes are laid on."""
    cfg = _defaults()
    if _host is not None:
        try:
            override = _host.plugin_config("tts")
        except Exception as e:
            # Best-effort: a config-layer failure must not break TTS, and is
            # logged so a silent revert to the template defaults is
            # diagnosable.
            logger.debug("tts: plugin_config('tts') failed (%s); "
                         "using template defaults for this request", e)
            override = {}
        if not all_keys:
            from localm.settings_schema import TTS_FIELDS
            described = {f.key for f in TTS_FIELDS}
            override = {k: v for k, v in override.items() if k in described}
        cfg.update({k: v for k, v in override.items() if v is not None})
    return cfg


@_router.get("/api/tts/status")
async def tts_status():
    return {"available": True, "engine": _resolved().get("engine", "kokoro")}


@_router.get("/api/tts/config")
async def tts_config(request: Request):
    """Resolved config plus the live net_mode: the Kokoro model is fetched by
    the browser directly, so the client needs net_mode (and whether
    net_allow_model_downloads exempts it) to gate that fetch itself
    (netpolicy.py never sees a browser-originated request). A caller that is
    not the owner gets the shipped values and the described settings only."""
    from localm.netpolicy import downloads_allowed_when_off, network_mode
    cfg = _resolved(all_keys=_host is None or _host.caller_is_owner(request))
    cfg["net_mode"] = network_mode()
    cfg["net_allow_model_downloads"] = downloads_allowed_when_off()
    return cfg


def register(host) -> None:
    global _host
    _host = host
    host.mount_static("static")          # -> /plugins/tts/ (public; SPA import()s it)
    host.mount_router(_router)           # -> /api/tts/* (scope-gated to "tts")
    host.mount_router(_speech_route.router)  # -> /v1/audio/speech (scope-gated to "tts")


def unregister() -> None:
    global _host
    _host = None
