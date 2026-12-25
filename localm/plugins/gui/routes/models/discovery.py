# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI model routes, discovery group: HuggingFace and CivitAI search and the
per-repo file listing with VRAM fit badges."""

from __future__ import annotations

import asyncio
import logging

from fastapi import Depends, FastAPI, HTTPException, Request

from localm import scopes
from localm.inference.http_server import caller_is_operator, require_scope
from localm.executor import get_plugin_executor
from localm.plugins.gui.routes.models._context import ModelRouteContext

logger = logging.getLogger("localm")


def _total_ram() -> int:
    """Installed RAM in bytes; 0 when it cannot be read."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except (ImportError, OSError) as e:
        logger.debug("could not read the installed RAM: %s", e)
        return 0
    except Exception as e:
        logger.warning("could not read the installed RAM, psutil failed: %r", e)
        return 0


def _hf_credential(request: Request) -> dict:
    """Keyword arguments for the HF helpers: none for the owner (the saved token
    is sent), ``token=""`` for any other caller (nothing is sent)."""
    return {} if caller_is_operator(request) else {"token": ""}


def _civitai_credential(request: Request) -> dict:
    """As :func:`_hf_credential`, for the CivitAI helpers' ``api_key``."""
    return {} if caller_is_operator(request) else {"api_key": ""}


def register(app: FastAPI, context: ModelRouteContext) -> None:
    # Search HuggingFace or CivitAI and show per-quant/per-file "fits your VRAM"
    # (HF) or license/NSFW/scan-status (CivitAI) badges. net_mode=off blocks it.

    def _discover_status(e: Exception) -> int:
        """403 for a request the network policy refused (net_mode off included),
        502 for a request to HuggingFace or CivitAI that failed (the error is
        raised from the transport or parse error, a host that did not resolve
        included), 422 for everything else (bad repo, no files, bad format
        token, bad type, and an error raised from another discovery error, such
        as a repo HuggingFace answered 401, 403 or 404 for). Decided by the
        error's attributes and cause, never by its text."""
        from localm.discover import DiscoverError
        from localm.model_manager.sources import ModelSourceError
        from localm.netpolicy import NetworkPolicyError, UnresolvableHost
        cause = e.__cause__
        if getattr(e, "off", False):
            return 403
        if cause is None or isinstance(cause, (DiscoverError, ModelSourceError)):
            return 422
        if isinstance(cause, NetworkPolicyError) and not isinstance(cause, UnresolvableHost):
            return 403
        return 502

    async def _run_discover(fn):
        """Run *fn* off the event loop; map DiscoverError/ModelSourceError to its
        HTTP status, with the error's own text."""
        from localm.discover import DiscoverError
        from localm.model_manager.sources import ModelSourceError
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(get_plugin_executor(), fn)
        except (DiscoverError, ModelSourceError) as e:
            raise HTTPException(_discover_status(e), str(e)) from e

    async def _vram_total(llama: bool):
        """Off-thread vram_capacity(), of the cards llama.cpp uses with *llama*, plus its extracted 'total' bytes, both
        of which discover_search/discover_files feed into fit_label().

        The returned dict's `free` is withheld unless the reading is BOTH fresh
        and device-global (sysstats._vram_reading_trusted, the same gate
        /api/vram-estimate and /api/stats apply). `total` is a static hardware
        fact and stands even under a stale or process-scoped probe. The second
        value is the ceiling a fit badge grades against: `total` lowered to the
        video memory Windows lets a process keep resident
        (VramSizingMixin.fit_ceiling), the figure a load is planned against."""
        from localm.discover import vram_capacity_joined
        from localm.sysstats import _vram_reading_trusted
        loop = asyncio.get_running_loop()
        info, status = await loop.run_in_executor(
            get_plugin_executor(), lambda: vram_capacity_joined(llama=llama, ask=False))
        vram = {"total": info.get("total")}
        if _vram_reading_trusted(info, status):
            vram["free"] = info.get("free")
        from localm.inference.backends.llamacpp._sizing import VramSizingMixin
        ceiling = await loop.run_in_executor(
            get_plugin_executor(), VramSizingMixin.fit_ceiling, vram.get("total"))
        if ceiling != vram.get("total"):
            vram["fit_total"] = ceiling
        return vram, ceiling

    @app.get("/api/discover/search", dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def discover_search(request: Request, q: str = "", limit: int = 20,
                               formats: str = "gguf",
                               types: str = "", source: str = "hf",
                               nsfw: bool = False):
        # `source` picks the provider; everything else keeps its existing meaning
        # for that provider. CivitAI results are returned close to CivitAI's own
        # shape (license flags, nsfw/nsfwLevel, modelVersions) rather than forced
        # through the HF result schema, which has no equivalent fields.
        if source == "civitai":
            from localm.model_manager.sources import civitai_search
            wanted_types = [t.strip() for t in types.split(",") if t.strip()]
            data = await _run_discover(
                lambda: civitai_search(q, limit=limit,
                                        types=wanted_types or None, nsfw=nsfw,
                                        **_civitai_credential(request)))
            return {"query": q, "source": "civitai", "results": data["items"],
                    "next_cursor": data.get("next_cursor")}
        # `formats` is a CSV of {gguf, hf} and `types` a CSV of MODEL_TYPES, both from
        # the search-page checkboxes. Empty tokens are dropped; hf_search raises
        # DiscoverError if none stay valid. An empty or absent `types` means an
        # untyped search (model_types=None). hf_backend_available lets the GUI warn
        # (not block) that a safetensors model needs the .[gpu] extra to run.
        from localm.discover import fit_label, hf_backend_available, hf_search
        wanted = [f.strip() for f in formats.split(",") if f.strip()]
        wanted_types = [t.strip().lower() for t in types.split(",") if t.strip()]
        model_types = wanted_types or None
        results = await _run_discover(
            lambda: hf_search(q, limit=limit, formats=wanted, model_types=model_types,
                              **_hf_credential(request)))
        # Attach a VRAM fit badge to results that carry a size estimate (HF results
        # with safetensors param metadata); GGUF results are sized per-file in the
        # /discover/files expander instead. fit_label yields "" when VRAM is unknown,
        # and a result with no size estimate keeps no fit.
        vram, total = await _vram_total("hf" not in wanted)
        ram = await asyncio.get_running_loop().run_in_executor(get_plugin_executor(), _total_ram)
        for r in results:
            if r.get("size_bytes"):
                r["fit"] = fit_label(r["size_bytes"], total)
                if total and ram and r["size_bytes"] > total + ram:
                    r["exceeds_memory"] = True
        return {"query": q, "source": "hf", "results": results, "vram": vram,
                "hf_backend_available": hf_backend_available()}

    @app.get("/api/discover/files", dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def discover_files(request: Request, repo: str, source: str = "hf",
                              legacy_formats: bool = False):
        # For source=civitai, `repo` is a CivitAI model VERSION id, not a repo.
        if source == "civitai":
            from localm.model_manager.sources import civitai_list_files
            files = await _run_discover(
                lambda: civitai_list_files(repo, include_legacy_formats=legacy_formats,
                                           **_civitai_credential(request)))
            return {"repo": repo.strip(), "source": "civitai", "files": files}
        from localm.discover import fit_label, hf_gguf_files
        files = await _run_discover(lambda: hf_gguf_files(repo, **_hf_credential(request)))
        vram, total = await _vram_total(True)
        models = []
        mmprojs = []
        drafts = []
        for f in files:
            f["fit"] = fit_label(f.get("vram_bytes", f["size_bytes"]), total,
                                 f.get("moe", False))
            role = f.get("role", "model")
            if role == "mmproj" or "mmproj" in f["file"].lower():
                mmprojs.append(f)
            elif role == "draft":
                drafts.append(f)
            else:
                models.append(f)
        return {"repo": repo.strip().strip("/"), "files": models, "mmprojs": mmprojs,
                "drafts": drafts, "vram": vram}
