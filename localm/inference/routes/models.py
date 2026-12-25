# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model routes: list, registry detail, and explicit load/unload.

Reads the live engine and inference semaphore from the http_server module
globals, so a model swap that reassigns them is reflected here.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request

import localm.inference.http_server as _hs
from localm import scopes
from localm.debuglog import logger
from localm.executor import get_plugin_executor


async def _body_fields(request: Request, allowed: tuple[str, ...]) -> dict:
    """Fields a model-lifecycle route reads from an optional JSON body.

    An empty body yields {}. Returns only keys listed in *allowed*; raises 400
    for a body that is not a JSON object or that carries any other key, naming
    the keys the route does read.
    """
    raw = await request.body()
    if not raw.strip():
        return {}
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Request body must be a JSON object") from None
    if not isinstance(body, dict):
        raise HTTPException(400, "Request body must be a JSON object")
    unknown = sorted(k for k in body if k not in allowed)
    if unknown:
        raise HTTPException(
            400,
            f"Unknown field(s) in request body: {', '.join(unknown)}. "
            f"This route reads: {', '.join(allowed)}")
    return body


def _opt_str(value, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise HTTPException(400, f"'{name}' must be a string")
    return value


def _opt_bool(value, name: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise HTTPException(400, f"'{name}' must be true or false")
    return value


def register(app: FastAPI, ctx) -> None:
    require_scope = _hs.require_scope

    def _openai_row(row: dict) -> dict:
        """*row* of ``model_in_use`` as an entry of ``GET /v1/models``."""
        return {"id": row["name"], "object": "model", "created": int(time.time()),
                "owned_by": "localm", **{k: v for k, v in row.items() if k != "name"}}

    @app.get("/v1/models",
             dependencies=[Depends(_hs.require_any_scope(scopes.MODELS_READ, scopes.CHAT))])
    async def list_models(request: Request):
        """The registered models. A key that may chat but not list models is told
        only the model that answers it, with ``limited`` true."""
        if not _hs.caller_grants(request, scopes.MODELS_READ):
            row = await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), _hs.model_in_use)
            return {"object": "list", "data": [_openai_row(row)] if row else [],
                    "limited": True}
        from localm.config import load_registry
        from localm.model_manager.registry import is_unlisted_entry
        registry = load_registry()
        _hs.prune_removed_models(registry)

        models = []
        now = int(time.time())
        all_model_names = {n for n, e in registry.items() if not is_unlisted_entry(e)}
        if _hs._default_model_name and _hs._default_model_name not in all_model_names:
            all_model_names.add(_hs._default_model_name)
            
        names = sorted(all_model_names)

        def _probe_capabilities() -> dict:
            from localm.model_manager import capabilities as _caps
            dir_cache: dict = {}
            return {n: (_caps.model_capability(n, _caps.VISION, reg=registry, dir_cache=dir_cache),
                        _caps.model_capability(n, _caps.AUDIO, reg=registry, dir_cache=dir_cache))
                    for n in names if n in registry}

        caps = await asyncio.get_running_loop().run_in_executor(
            get_plugin_executor(), _probe_capabilities)

        for name in names:
            engine = _hs._engines.get(name)
            loaded = engine.loaded if engine is not None else False
            row = {
                "id":       name,
                "object":   "model",
                "created":  now,
                "owned_by": "localm",
                "loaded":   loaded,
                # True for the active model: the default routing target.
                "active":   name == _hs._active_model_name,
            }
            vision, audio = caps.get(name, (None, None))
            if vision is not None:
                row["vision"] = vision
            if audio is not None:
                row["audio_input"] = audio
            models.append(row)

        return {
            "object": "list",
            "data": models,
        }

    @app.get("/v1/models/{model_id}",
             dependencies=[Depends(_hs.require_any_scope(scopes.MODELS_READ, scopes.CHAT))])
    async def model_detail(request: Request, model_id: str):
        """Registry metadata for one model: path, source, size, hash, aliases. A
        key that may chat but not list models gets the short entry of the model
        that answers it, and 403 for any other name."""
        if not _hs.caller_grants(request, scopes.MODELS_READ):
            row = await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), _hs.model_in_use)
            if row is None or model_id != row["name"]:
                raise HTTPException(403, f"Key lacks required scope: {scopes.MODELS_READ}")
            return {**_openai_row(row), "limited": True}
        from localm.config import load_registry
        from localm.model_manager import _entry_path
        registry = load_registry()
        _hs.prune_removed_models(registry)
        entry = registry.get(model_id)

        # If it is the default startup model but not in registry, provide a virtual entry
        if entry is None and _hs._default_model_name == model_id:
            # os.path.abspath, not resolve(): strips '..' against the cwd with no
            # filesystem call and no symlink traversal.
            _startup = getattr(_hs._engine, "model_path", "")
            entry = {"path": os.path.abspath(_startup) if _startup else "",
                     "source": "startup"}

        if entry is None:
            raise HTTPException(404, f"Model not registered: {model_id}")

        # A non-dict registry value is not a usable model record: 404, not a 500
        # from entry.get(...) below. A dict entry with a missing / null /
        # non-string / empty path is still rendered as a pathless model.
        if not isinstance(entry, dict):
            raise HTTPException(404, f"Model not registered: {model_id}")

        # _entry_path -> None for a missing / null / non-string / empty path; treat
        # that as pathless ("") so the `if path:` guard below scrubs it.
        epath = _entry_path(entry)
        path = epath if epath is not None else ""
        p = Path(path)
        size = None
        # Tri-state; None omits the key below. Stays None for a pathless entry and
        # for the virtual startup entry, which is absent from ``registry``.
        vision = None
        audio = None
        integrity = None
        # Only stat/walk a real path: Path("") resolves to "." and would walk the
        # server's CWD.
        if path:
            # Runs off the event loop; the syscalls below are unbounded (rglob("*")
            # walks a whole directory tree, a UNC path blocks in the SMB redirector).
            def _measure() -> int | None:
                try:
                    if p.is_file():
                        return p.stat().st_size
                    if p.is_dir():
                        from localm.inference.residency import alternate_layout_files
                        skipped = alternate_layout_files(p)
                        return sum(f.stat().st_size for f in p.rglob("*")
                                   if f.is_file() and f not in skipped)
                except OSError:
                    pass
                return None

            # The blocking probes in one executor hop. The capability probes
            # stat the same path, may glob its folder for an mmproj sibling and
            # may read a small JSON or GGUF header, so they must not run on the
            # loop either.
            def _probe() -> tuple:
                from localm.model_manager import (
                    model_audio_capability, model_vision_capability, model_scan)
                dir_cache: dict = {}
                try:
                    summary = model_scan.integrity_summary(entry, p)
                    # A folder of a kind the scan does not check has no summary here.
                    if summary in ({"state": model_scan.STATE_MISSING}, {"state": model_scan.STATE_STALE}) and (
                            not model_scan.scannable(p)):
                        summary = None
                except Exception:  # noqa: BLE001 - a record that cannot be read answers as unreadable.
                    logger.warning("could not read the integrity record of %s", model_id,
                                   exc_info=True)
                    summary = {"state": model_scan.STATE_UNREADABLE}
                return (_measure(),
                        model_vision_capability(model_id, reg=registry,
                                                dir_cache=dir_cache),
                        model_audio_capability(model_id, reg=registry,
                                               dir_cache=dir_cache),
                        summary)

            loop = asyncio.get_running_loop()
            size, vision, audio, integrity = await loop.run_in_executor(
                get_plugin_executor(), _probe)
        aliases = sorted(
            n for n, e in registry.items()
            # Skip a non-dict sibling entry: its .get would AttributeError.
            if isinstance(e, dict) and e.get("path") == path and n != model_id
        )
        out = {
            "id": model_id,
            "object": "model",
            "owned_by": "localm",
            # Basename only, never the absolute path. Backslashes are normalised to
            # "/" first so a Windows-style path also splits correctly on POSIX.
            "path": Path(str(path).replace("\\", "/")).name if path else "",
            "source": entry.get("source", ""),
            "sha256": entry.get("sha256"),
            "size_bytes": size,
            "aliases": aliases,
            "active": _hs._active_model_name == model_id,
            "loaded": model_id in _hs._engines and _hs._engines[model_id].loaded,
            "model_type": entry.get("model_type", "llm"),
        }
        if entry.get("revision"):
            out["revision"] = str(entry["revision"])
        # The "llm" above is a default, not a recorded fact. This flag is emitted
        # only when the entry records no model_type.
        from localm.model_manager import has_recorded_model_type
        if not has_recorded_model_type(entry):
            out["model_type_recorded"] = False
        # true / false / key absent. Absent means the model's files could not be
        # inspected, which is not the same claim as false.
        if vision is not None:
            out["vision"] = vision
        if audio is not None:
            out["audio_input"] = audio
        if integrity is not None:
            from localm.model_manager import model_scan
            out["integrity"] = model_scan.scrub_summary(integrity, _hs.path_formatter(request))
        resident = _hs._engines.get(model_id)
        applied = getattr(resident, "applied_adapters", None) if resident is not None else None
        if isinstance(applied, list) and applied and out["loaded"]:
            out["adapters"] = applied
        from localm import peer_routing
        route = peer_routing.get_route(model_id)
        if route is not None:
            out["peer_route"] = route.safe_dict()
        return out

    @app.post("/v1/models/unload",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def unload_model(request: Request, model: str | None = None,
                           force: bool | None = None, media: bool | None = None):
        """
        Release model(s) from GPU/CPU memory.

        With no `model`, releases every currently loaded model, which frees
        the GPU memory for a VRAM-intensive task such as ComfyUI generation.
        With `model` set, releases only that one and leaves any other loaded
        models untouched. An unregistered `model` answers 404. Either way, the
        next matching /v1/chat/completions call reloads the model.

        A model still busy with a request is not cut off unless `force` is
        true (a query parameter or JSON body field, like `model`). Without it, a busy chat model
        gets a short wait to finish, then stays loaded with its reply running:
        a named one answers `{"status": "confirm_required", "model": ...,
        "detail": ...}`, and an unload of everything lists it in
        `skipped_in_use` and describes it in `confirm_required`
        (`{name: description}`); a busy embedding, reranker or speech model
        answers `{"status": "in_use", ...}` (named) or is skipped the same way
        under its kind. Retrying with `force=true` stops the busy requests (the
        reply being written is cut off) and unloads the model.

        An unload of everything also stops this server's own native media
        runtimes (the image/video worker and the music runtime) that no job is
        using, listed under `unloaded_other`; one a job is using stays running,
        even with `force`, and is listed in `skipped_in_use` and
        `media_left_running`. `media=false` (a query parameter) leaves them
        loaded.

        `model`, `force` and `media` are read from the query string or from a
        JSON body; the query wins when both are given. A body key other than
        those answers 400.
        """
        body = await _body_fields(request, ("model", "force", "media"))
        if model is None:
            model = _opt_str(body.get("model"), "model")
        force = _opt_bool(force if force is not None else body.get("force"), "force", False)
        media = _opt_bool(media if media is not None else body.get("media"), "media", True)
        if model:
            from localm.config import load_registry
            if (model not in load_registry() and model != _hs._default_model_name
                    and model not in _hs._engines):
                raise HTTPException(404, f"Model not registered: {model}")
            return await _hs.unload_one_model(model, force=force)
        return await _hs.unload_all_models(force=force, media=media)

    @app.post("/v1/models/rename",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def rename_model(request: Request, model: str | None = None,
                           new_name: str | None = None):
        """
        Rename a registered model (`model`) to `new_name`.

        Unlike an alias, the old name stops working: the registration moves to
        the new name, and config, job and RAG references to the old name are
        updated where possible. A model that is currently loaded keeps serving
        under the new name.

        `model` and `new_name` are read from the query string or a JSON body;
        a body key other than those answers 400.
        """
        body = await _body_fields(request, ("model", "new_name"))
        if model is None:
            model = _opt_str(body.get("model"), "model")
        if new_name is None:
            new_name = _opt_str(body.get("new_name"), "new_name")
        if not model or not new_name:
            raise HTTPException(400, "'model' and 'new_name' are required")
        return await _hs.rename_registered_model(model, new_name)

    @app.post("/v1/models/load",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def load_model(request: Request, model: str | None = None):
        """
        Load a model into memory ahead of the first inference request.

        With no `model`, loads the model an unnamed request would use: the
        model currently loaded, else the one most recently unloaded, else the
        configured default. Answers 503 when there is none. Returns `status`
        `loaded`, `already_loaded` or `peer_routed` (the model is routed to a
        peer instance), with the model name.

        `model` is read from the query string or a JSON body; a body key other
        than `model` answers 400.
        """
        body = await _body_fields(request, ("model",))
        if model is None:
            model = _opt_str(body.get("model"), "model")
        # "localm" is the default-model sentinel: it names the same model an
        # unnamed request would use.
        name = (model if model and model != "localm"
                else _hs._resolve_unnamed_model_name() or model)
        if not name:
            raise HTTPException(503, "No model specified or configured to load")

        from localm import peer_routing
        route = peer_routing.get_route(name)
        if route is not None:
            return {"status": "peer_routed", "model": name, "peer": route.safe_dict()}

        already = False
        if name in _hs._engines and _hs._engines[name].loaded:
            already = True

        engine = await _hs.get_engine(name, caller=request)
        status = "already_loaded" if already else "loaded"
        # Adds gpu_layers_offloaded/gpu_layers_total/degraded when the backend can
        # report them, so a partial GPU offload is distinguishable from a full one.
        return {"status": status, "model": engine.display_name,
                **_hs._gpu_placement_fields(engine)}

    @app.get("/v1/models/{model_id}/hold", include_in_schema=False,
             dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def model_file_hold(model_id: str, going: Annotated[list[str] | None, Query()] = None,
                              delete_file: bool | None = None):
        """Whether a LOADED engine in THIS server is holding the file that
        removing *model_id* would delete, together with the names *going* and with
        *delete_file* as the removal has it.

        Exists for a caller in ANOTHER PROCESS. ``localm rm`` and the MCP
        ``remove_model`` tool delete registry entries without ever contacting a
        running server, and the guard that answers this question reads this
        process's own engine map, so no amount of care in the other process can
        reach it. Asking over HTTP is the only way those callers can find out,
        and the answer has to come from here rather than be re-derived there: a
        second opinion about whether a file is in use is free to disagree with
        this one, and the disagreement is only ever discovered by a user whose
        model file is gone.

        ``held`` is a tri-state, and the third state is the load-bearing one.
        true/false are answers; ``reason`` non-null alongside ``held: true``
        means holding could not be RULED OUT rather than proven, which the
        guard treats as a refusal. A caller must not collapse those two into
        one message: "your model is in use" and "I could not establish that it
        is not" send a user looking in different places.

        Not in the OpenAPI schema: this is internal coordination between two
        localm processes, not part of the OpenAI-compatible surface.
        """
        from localm.config import load_registry
        registry = load_registry()
        if model_id not in registry:
            raise HTTPException(404, f"Model not registered: {model_id}")
        # Off the event loop: the guard resolves registry paths, and a UNC
        # entry blocks in the SMB redirector (same reason model_detail offloads
        # its stat/rglob).
        loop = asyncio.get_running_loop()
        hold = await loop.run_in_executor(
            get_plugin_executor(), _hs.loaded_engine_holding_model_file,
            model_id, registry, going or (), delete_file)
        if hold is None:
            return {"held": False}
        return {"held": True, "key": hold.key, "reason": hold.reason}
