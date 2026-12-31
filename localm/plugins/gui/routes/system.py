# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI system routes: hardware-monitor stats, the companion-app address, and the
per-key navigation entitlements.

These read framework state off ``app.state`` (the bind host, the plugin manager)
rather than the shared ``ctx``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Request

import localm.plugins.gui.web as _web
from localm import scopes
from localm.inference.http_server import (_require_auth, caller_grants,
                                          caller_is_operator, caller_scopes,
                                          effective_fs_access, preview_allowed,
                                          require_scope)
from localm.executor import get_plugin_executor


def _probe_available(what: str, fn) -> bool:
    """Best-effort "is this optional feature configured" probe, isolated per
    feature.

    ONE probe per try block. Bundled, an exception in the FIRST leaves the others
    at their fail-closed default even though their own functions were never
    called - a raise inside ``issue_tracker.available()`` would withdraw the
    UPDATE banner, a feature it has nothing to do with, since the two read
    independent endpoints.

    Fails CLOSED - hiding a control that might not work beats offering one that
    errors - and logs the failure rather than failing closed silently. DEBUG
    rather than WARNING: this runs on every GUI capability fetch, so a broken
    probe would flood at warning level. The user-visible consequence is the
    missing button; this line is the detail behind it."""
    try:
        return bool(fn())
    except Exception:
        from localm.debuglog import logger as _dbg
        _dbg.debug("gui capabilities: the %s probe failed; reporting it "
                   "unavailable for this request", what, exc_info=True)
        return False


def _bugreport_upload_available() -> bool:
    from localm import bugreport
    return bugreport.upload_available()


def _issues_available() -> bool:
    from localm import issue_tracker
    return issue_tracker.available()


def _update_available() -> bool:
    from localm import updater
    return updater.available()


def register(app: FastAPI, ctx) -> None:

    @app.get("/api/stats", dependencies=[Depends(_require_auth)])
    async def gui_stats():
        """Live system load for the status-bar hardware monitor: CPU %, RAM,
        VRAM, and (NVIDIA only) GPU utilisation. Any section that cannot be
        measured on this box is simply absent - the frontend renders what it
        gets. Runs off-thread so a slow probe (e.g. nvidia-smi) never blocks
        the event loop. Answers within ``sysstats.STATS_REPLY_BUDGET_S`` even
        when the probe thread stalls, from ``sysstats.cached_stats()``."""
        from localm import sysstats
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(get_plugin_executor(), sysstats.system_stats)
        try:
            return await asyncio.wait_for(asyncio.shield(fut),
                                          sysstats.STATS_REPLY_BUDGET_S)
        except TimeoutError:
            return sysstats.cached_stats()

    @app.get("/api/companion", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def gui_companion():
        """LAN / Tailscale address a phone should open to reach THIS server, for
        the Companion-app card. The card builds full URLs from these plus the
        browser's own scheme + port (the server listens on one port across every
        interface), so it never shows the meaningless loopback address. On the
        default loopback bind (``localm gui``) no phone can connect yet, so
        ``network_bind`` is False and the card explains how to bind to the
        network instead.

        Runs off-thread: companion_addresses() can block on DNS/socket calls
        (_host_ips's gethostbyname_ex, _iface_ips's psutil scan), same reason
        /api/stats offloads its own probe so a slow lookup never blocks the
        event loop."""
        from localm import tls
        bind_host = getattr(app.state, "bind_host", "127.0.0.1")
        loop = asyncio.get_running_loop()
        addrs = await loop.run_in_executor(get_plugin_executor(), tls.companion_addresses)
        return {
            "network_bind": not _web._is_loopback_host(bind_host),
            "lan": addrs.get("lan") or "",
            "tailscale": addrs.get("tailscale") or "",
            # A CONFIGURED network bind that was not applied at startup names its
            # blocker here (no strong API key / TLS unavailable), else "". The
            # card shows it, so setting Bind address and restarting does not look
            # like it silently did nothing.
            "bind_fallback": getattr(app.state, "bind_fallback", None) or "",
        }

    @app.get("/api/start-notes",
             dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def gui_start_notes():
        """What this server started without (startnotes.notes()): ``{"notes": [{"kind",
        "params"}]}``."""
        from localm import startnotes
        return {"notes": startnotes.notes()}

    @app.get("/api/capabilities", dependencies=[Depends(_require_auth)])
    async def gui_capabilities(request: Request,
                               caller: Optional[set] = Depends(caller_scopes)):
        """Effective navigation entitlements for the CURRENT key, so the GUI shows
        ONLY the tabs this key can actually use - a capability the key's scopes do
        not grant is never rendered (no show-then-'no access').

        Baseline-gated (any valid key): a key must be able to learn its OWN
        entitlements without holding plugins:read, otherwise a narrow key could
        never see the tabs it IS allowed. In open mode (no key configured) caller
        is None and everything is granted. The chat tab always stays: a key without
        the scope 'chat' reads there why it cannot chat."""
        held = caller                      # None => open mode / full access
        def granted(required: str) -> bool:
            return caller_grants(request, required)
        core = scopes.core_reads(granted)
        mgr = getattr(app.state, "plugin_manager", None)
        plugins, suggest = [], True
        if mgr is not None:
            await mgr.reconcile_off_loop()
            from starlette.concurrency import run_in_threadpool

            from localm.plugins import catalog
            await catalog.check_hardware_off_loop()
            state = await run_in_threadpool(mgr.api_state)
            suggest = bool(state.get("suggest_plugins", True))
            # Only surface plugins this key's scopes grant; renderNav still filters
            # to active+tab, and the command-hint map keeps inactive-but-granted
            # entries so "/cmd needs the X plugin" still works for a scoped key.
            for p in state.get("plugins", []):
                scope = p.get("scope") or p.get("name") or ""
                if granted(scopes.RAG_SEARCH if scope == scopes.RAG else scope):
                    plugins.append(p)
        # Three INDEPENDENT optional features, probed independently through
        # _probe_available rather than a shared try block. Each shows its control
        # only when it will actually work; a probe that raises reports only ITS
        # OWN feature unavailable, and says so in the debug log.
        bug_upload = _probe_available("bug-report upload",
                                      _bugreport_upload_available)
        issues_avail = _probe_available("issues view", _issues_available)
        update_avail = _probe_available("update channel", _update_available)
        fs_access = effective_fs_access(request)
        bind_host = getattr(app.state, "bind_host", "127.0.0.1")
        from localm.inference.app_assembly.security import canvas_navigation_allowed
        from localm.plugins.deps_task import may_install_packages
        from localm.updater import in_container_image
        return {"scopes": sorted(held) if held else [], "open": held is None,
                "core": core, "plugins": plugins, "suggest_plugins": suggest,
                "bugreport_upload": bug_upload,
                "issues_available": issues_avail, "update_available": update_avail,
                # Host-filesystem reach for this caller ("none"|"shared"|"host"),
                # so the GUI hides host-path config fields and the host file
                # browser from a key that lacks it (server still enforces).
                "fs_access": fs_access,
                # Whether /api/fs/save-text (host fs reach AND config:write)
                # accepts this caller, and whether the server listens past
                # loopback (a browser on another device may then be the caller).
                "fs_save": fs_access == "host" and granted(scopes.CONFIG_WRITE),
                # Whether POST /api/doctor/run accepts this caller.
                "model_scan": granted(scopes.CONFIG_WRITE),
                # What this caller may do with Knowledge: everything, search and add
                # (changing only what it added), search, or nothing.
                "knowledge": next((may for scope, may in ((scopes.RAG, "all"),
                                  (scopes.RAG_ADD, "add"), (scopes.RAG_SEARCH, "search"))
                                  if granted(scope)), ""),
                # What this caller may change, for the sentences that name a button.
                "may": {"owner": caller_is_operator(request),
                        "settings": granted(scopes.CONFIG_WRITE),
                        "models": granted(scopes.MODELS_WRITE),
                        "web": granted(scopes.WEB),
                        "keys": granted(scopes.KEYS_ADMIN),
                        "plugins": granted(scopes.PLUGINS_ADMIN),
                        "packages": granted(scopes.PLUGINS_ADMIN) and may_install_packages(request)},
                # Whether LocaLM runs from its container image, whose environment a new
                # container does not take over.
                "container": in_container_image(),
                "network_bind": not _web._is_loopback_host(bind_host),
                # Whether to offer the sandboxed artifact preview canvas to this
                # caller (gui_preview_enabled, then gui_preview_owner_only).
                "preview": preview_allowed(request),
                # Whether the canvas frame may load another page
                # (canvas_allow_navigation).
                "canvas_navigation": canvas_navigation_allowed()}

    @app.get("/api/backend", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def gui_backend(loading: str = ""):
        """The llama.cpp runtime backend actually installed on this box, the one
        localm loads (``in_use``, ``in_use_source``: "provisioned", "binary_dir"
        or "LLAMA_CPP_LIB"), every detected GPU vendor (``vendors``; ``vendor``
        is the first), the user's chosen backend when a different one is
        installed (``requested``, ``requested_reason``), the display names of the
        graphics cards (``cards``) and the makers of the ones without a name
        (``unnamed_cards``), whether they could be read (``gpu_state``: "found",
        "none" or "unknown"), every build this system can install judged for them
        (``builds``: ``key``, ``verdict``, ``reason``, ``card``, ``found`` and
        ``maker`` of ``localm.runtime_choice.Build``), for *loading*, the name of a
        model being loaded, whether the NVIDIA driver compiles the engine for this
        machine's card at its first use (``driver_prepares_engine``), plus enough hardware
        context for Settings to show it and, at most, offer a dismissable hint -
        NEVER to auto-switch anything. An update must never
        silently re-provision a different backend than the one already
        running (see updater._installed_backend()); this route is purely
        informational.

        Runs off-thread: hwdetect.detect() shells out (nvidia-smi/wmic/lspci),
        same reason /api/gpus and /api/stats offload their own probes so a
        slow driver never blocks the event loop."""
        from localm import hwdetect, runtime_choice, setup_llama
        from localm.inference.backends.llamacpp import _loader
        loop = asyncio.get_running_loop()

        def _read():
            installed = None
            try:
                installed = setup_llama.installed_backend()
            except Exception:
                pass
            choice = None
            try:
                choice = setup_llama.backend_choice()
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("/api/backend: the backend choice could not be read: %s", e)
            use = setup_llama.runtime_in_use()
            vendor = recommended = None
            vendors: list = []
            cards: list = []
            unnamed: list = []
            builds: list = []
            gpu_state = "unknown"
            prepares = False
            if loading and use["backend"] == "cuda":
                try:
                    from localm.config import load_registry
                    from localm.inference.engine import _is_gguf
                    from localm.model_manager import _entry_path
                    from localm.setup_llama.cuda import driver_compiles
                    path = _entry_path(load_registry().get(loading) or {})
                    prepares = path is not None and _is_gguf(str(path)) and driver_compiles(Path(use["dir"]))
                except Exception as e:
                    from localm.debuglog import logger as _dbg
                    _dbg.debug("/api/backend: whether the driver prepares the engine is not known: %s", e)
            try:
                det = hwdetect.detect()
                vendors = list(det.vendors)
                vendor = det.vendors[0] if det.vendors else None
                recommended = hwdetect.recommended_install_backend(det)
                gpu_state = det.gpu_state
                cards = [*det.gpu_labels, *det.other_gpus]
                named = {hwdetect.label_vendor(n) for n in det.gpu_labels}
                unnamed = [hwdetect.vendor_label(v) for v in det.vendors if v not in named]
                builds = [{"key": b.key, "verdict": b.verdict, "reason": b.reason, "card": b.card,
                           "found": b.params.get("found", ""), "needs": b.params.get("needs", ""),
                           "maker": b.params.get("maker", "")}
                          for b in runtime_choice.judge_builds(det)]
            except Exception:
                pass
            return {"installed": installed, "vendor": vendor, "vendors": vendors,
                    "recommended": recommended,
                    "cards": cards, "unnamed_cards": unnamed, "gpu_state": gpu_state, "builds": builds,
                    "warning": _loader.last_runtime_resolution_warning(),
                    "requested": choice["requested"] if choice else None,
                    "requested_reason": choice["reason"] if choice else None,
                    "driver_prepares_engine": prepares,
                    "in_use": use["backend"], "in_use_source": use["source"]}

        return await loop.run_in_executor(get_plugin_executor(), _read)
