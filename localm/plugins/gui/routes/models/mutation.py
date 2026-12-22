# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI model routes, registry mutation group: remove, alias, rename, set type
and relocate a registered model."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request

from localm import pathsafe
from localm import scopes
from localm.inference.http_server import (principal_id, require_fs_host,
                                          require_scope)
import localm.inference.http_server as _hs
from localm.executor import get_plugin_executor
from localm.plugins.gui.routes.models._context import (ModelRouteContext,
                                                       _require_registered,
                                                       resident_engine)
from localm.plugins.gui.web import (AdapterAttachRequest, AdapterDetachRequest,
                                    AliasRequest, ModelConvertRequest, IntegrityKeepRequest, RelocateModelRequest,
                                    PutBackModelRequest, RemoveModelRequest, RenameModelRequest,
                                    SetTypeRequest)


def register(app: FastAPI, context: ModelRouteContext) -> None:
    jobs = context.jobs

    async def _removal_plan(names: list[str]):
        from localm.model_manager import removal
        if not names:
            raise HTTPException(400, "No model named")
        try:
            return await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), removal.plan, names)
        except removal.RemovalError as e:
            raise HTTPException(404, str(e)) from e

    @app.post("/api/models/remove/preview",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_remove_preview(req: RemoveModelRequest, request: Request):
        """What removing the models does; changes nothing. ``models`` holds per model its
        ``outcome`` (``delete``: its files can be deleted; ``shared``, ``outside``,
        ``linked``, ``missing``, ``corrupt``: they stay), ``path``, ``files``, ``size``,
        ``used_by``, ``unknown`` (weight files in its folder that are not its own),
        ``projector_used_by`` and ``projector_of``. ``projectors`` are the vision projectors
        that go too. Pass ``id`` back as ``preview_id``."""
        plan = await _removal_plan(req.names())
        show = _hs.path_formatter(request)

        def _files(items) -> list:
            return [{"path": show(f.path), "size": f.size, "frees_space": f.frees} for f in items]

        return {"id": plan.id, "size": plan.size, "models": [{
            "name": m.name, "outcome": m.outcome,
            "path": show(m.path) if m.path is not None else None,
            "files": _files(m.files), "size": m.size, "used_by": m.used_by,
            "unknown": m.unknown, "projector_used_by": m.projector_used_by,
            "projector_of": m.projector_of, "listed": m.listed,
            "loaded": bool(getattr(_hs._engines.get(m.name), "loaded", False)),
        } for m in plan.models], "projectors": [
            {"path": show(p), "files": _files(items),
             "outside": all(m.outcome == "outside" for m in plan.models if m.projector == p)}
            for p, items in plan.projectors.items()]}

    @app.post("/api/models/remove", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_remove(req: RemoveModelRequest, request: Request):
        """Take models off the list, as a job. Their files stay unless ``delete_files`` is
        true; then the files of each model whose preview says ``delete`` are deleted. 409
        when a loaded model has one of those files open, or when they are not what
        ``preview_id`` showed. With ``unload`` the loaded models are unloaded first:
        ``{"status": "confirm_required", "detail"}`` asks to repeat with ``force``
        because one is busy."""
        names = req.names()
        plan = await _removal_plan(names)
        if req.preview_id is not None and req.preview_id != plan.id:
            raise HTTPException(409, "The model files or names changed since this was shown. "
                                     "Nothing was removed; look at it again.")
        if req.unload:
            for m in plan.models:
                result = await _hs.unload_one_model(m.name, force=req.force)
                if result.get("status") in ("confirm_required", "in_use"):
                    return {"status": "confirm_required", "model": m.name,
                            "detail": result.get("detail") or f"{m.name} is in use."}
            await _stop_idle_media(plan)
        if req.delete_files:
            await _refuse_held(plan)
        flags = ["--delete-files"] if req.delete_files else []
        job = jobs.start_cli("remove", ["rm", "--yes", *flags, "--expect", plan.id, "--", *names],
                             owner=principal_id(request))
        return {"job_id": job.id}

    async def _stop_idle_media(plan) -> None:
        """Stop the idle native media runtimes when they have a model of *plan* loaded."""
        from localm.model_manager import removal
        from localm.vram import native_media_model_files, stop_idle_native_media

        def _stop() -> None:
            loaded = native_media_model_files()
            if loaded and any(m.path is not None and removal.held_by(
                    removal.paths_of(m.name), loaded) for m in plan.models):
                stop_idle_native_media()
        await asyncio.get_running_loop().run_in_executor(get_plugin_executor(), _stop)

    async def _refuse_held(plan) -> None:
        """409 when a model loaded in this server has a file open that would be deleted."""
        from localm.config import load_registry
        registry = load_registry()
        loop = asyncio.get_running_loop()
        for m in plan.models:
            if m.outcome not in ("delete", "outside"):
                continue
            # Compared by file, not by name: a rename in another process does not change
            # the name a model was loaded under. Off the event loop: it resolves paths.
            hold = await loop.run_in_executor(
                get_plugin_executor(), _hs.loaded_engine_holding_model_file,
                m.name, registry, True)
            if hold is None:
                continue
            if hold.reason is None:
                raise HTTPException(409, f"Cannot delete the files of '{m.name}' - they are still "
                                         f"loaded as '{hold.key}'. Unload it first.")
            raise HTTPException(409, f"Cannot delete the files of '{m.name}' - '{hold.key}' is "
                                     f"loaded and {hold.reason}, so it cannot be ruled out as "
                                     f"holding this file. Unload it first.")

    @app.post("/api/models/mark-own",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def mark_models_own(request: Request):
        """Owner only (403 otherwise): mark every model that is in the models folder now as
        localm's own, so that its files can be deleted there when that folder is a link.
        Models added later are not marked. ``{"marked", "models"}``: how many were newly
        marked, of how many in the folder."""
        if not _hs.caller_is_operator(request):
            raise HTTPException(403, "Only the owner can mark models as localm's own.")
        from localm.model_manager import removal
        try:
            marked, total = await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), removal.mark_all_ours)
        except TimeoutError as e:
            raise HTTPException(503, "The model list is busy; nothing was marked. Try again.") from e
        return {"marked": marked, "models": total}

    @app.get("/api/models/kept", dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def kept_models(request: Request):
        """The models taken off the list whose files are still in localm's folder:
        ``{"models": [{"name", "path", "size", "deletable"}]}``."""
        from localm.model_manager import removal
        rows = await asyncio.get_running_loop().run_in_executor(
            get_plugin_executor(), removal.kept_list)
        show = _hs.path_formatter(request)
        return {"models": [{**row, "path": show(row["path"])} for row in rows]}

    @app.post("/api/models/kept/put-back",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def put_back_model(req: PutBackModelRequest):
        """List a kept model again, as it was. 404 when there is none of that name."""
        from localm.model_manager import removal
        try:
            name = await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), removal.put_back, req.model)
        except removal.RemovalError as e:
            raise HTTPException(404, str(e)) from e
        return {"status": "listed", "model": name}

    @app.post("/api/models/alias", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_alias(req: AliasRequest):
        registry = _require_registered(req.model)
        # alias_model stores under the SANITIZED name (a space / slash / colon can
        # never become a raw registry key), so precheck against that same name and
        # report it back.
        from localm.model_manager import _sanitize_name, alias_model
        alias = _sanitize_name(req.alias)
        if alias in registry:
            raise HTTPException(409, f"Name already taken: {alias}")
        loop = asyncio.get_running_loop()
        try:
            created = await loop.run_in_executor(
                get_plugin_executor(), alias_model, req.model, req.alias)
        except Exception as e:
            raise HTTPException(400, f"Alias failed: {e}") from e
        if not created:
            # alias_model returns False for "model vanished" and "name taken" alike,
            # and both were prechecked above, so reaching here means a concurrent
            # writer won the race. Report which one it lost.
            from localm.config import load_registry
            if req.model not in load_registry():
                raise HTTPException(404, f"Model not registered: {req.model}")
            raise HTTPException(409, f"Name already taken: {alias}")
        return {"status": "aliased", "model": req.model, "alias": alias}

    @app.post("/api/models/rename", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_rename(req: RenameModelRequest):
        """Rename a registered model. Unlike alias, the OLD name stops
        working - this MOVES the registration (plus best-effort migrates
        config/jobs/RAG references that named it). Renaming the currently
        ACTIVE (or merely loaded) model is allowed: the live engine is
        re-keyed in place right after the registry move, so it keeps serving
        under its new name instead of being orphaned under the old one.

        The registry move and the re-key are one operation, not two steps a
        route is trusted to perform in order, so both this and the /v1 sibling
        go through the single helper that pairs them."""
        return await _hs.rename_registered_model(req.model, req.new_name)

    @app.post("/api/models/type", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_set_type(req: SetTypeRequest):
        """Change a registered model's type (the one-click set-type control). A
        type='unknown' model is not auto-loaded as chat but stays runnable by name;
        this corrects a mis-detected or bulk-imported model's type."""
        from localm.model_manager import MODEL_TYPES, set_model_type
        _require_registered(req.model)
        if req.model_type not in MODEL_TYPES:
            raise HTTPException(
                400, f"Invalid type: {req.model_type}. "
                     f"One of: {', '.join(sorted(MODEL_TYPES))}")
        loop = asyncio.get_running_loop()
        ok = await loop.run_in_executor(
            get_plugin_executor(), set_model_type, req.model, req.model_type)
        if not ok:
            raise HTTPException(400, f"Could not set type for {req.model}")
        return {"status": "typed", "model": req.model, "model_type": req.model_type}

    @app.post("/api/models/convert", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_convert(req: ModelConvertRequest, request: Request):
        """Convert a model whose weight types llama.cpp cannot read, as a job:
        ``mode`` ``copy`` writes and registers a converted copy beside the model
        file, ``in_place`` replaces the file. The job's last progress event has
        phase ``done`` and the ``name`` of the model that can be loaded. 409
        when the model needs no conversion or a conversion is running."""
        from localm.model_manager import _entry_path, gguf_repack
        from localm.model_manager.convert import convert_registered
        registry = _require_registered(req.model)
        ep = _entry_path(registry[req.model])
        refusal = "This model does not need converting."
        if ep is None:
            raise HTTPException(409, refusal)
        source = Path(ep)
        loop = asyncio.get_running_loop()
        reason = await loop.run_in_executor(get_plugin_executor(),
                                            gguf_repack.unconvertible_message, source)
        if reason:
            raise HTTPException(409, reason)
        if not await loop.run_in_executor(get_plugin_executor(),
                                          gguf_repack.needs_conversion, source):
            raise HTTPException(409, refusal)
        if jobs.has_running("model-convert"):
            raise HTTPException(409, "A model is being converted already.")

        def _convert(job):
            said = [-1]

            def _progress(done, total):
                percent = done * 100 // total if total else 100
                if percent != said[0]:
                    said[0] = percent
                    job.progress(phase="converting", done=done, total=total,
                                 unit="bytes", name=req.model)

            try:
                name = convert_registered(
                    req.model, req.mode, cancel=job.cancel_event, progress=_progress,
                    announce=lambda line: job.push({"type": "line", "text": line}))
            except gguf_repack.ConversionCancelled:
                job.raise_if_cancelled()
                return False
            except (gguf_repack.ConversionImpossible, OSError) as e:
                job.push({"type": "line", "text": f"Conversion failed: {e}"})
                return False
            job.push({"type": "line", "text": f"Converted. Load {name}."})
            job.progress(phase="done", done=1, total=1, unit="models", name=name)
            return True

        job = jobs.start_fn("model-convert", _convert, owner=principal_id(request),
                            label=f"Convert {req.model}")
        return {"job_id": job.id}

    @app.post("/api/models/integrity/keep", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_integrity_keep(req: IntegrityKeepRequest):
        """Keep a model as it is despite its integrity findings (the GUI's Keep
        anyway): the findings of its current stored scan are acknowledged on every
        entry of the same file until the file changes. 409 when the model has no
        current scan with findings."""
        from localm.model_manager import _entry_path, model_scan
        registry = _require_registered(req.model)
        ep = _entry_path(registry[req.model])

        def _keep():
            if ep is None:
                return None
            path = Path(ep)
            rec = model_scan.stored_result(registry[req.model], path)
            if rec is None or rec.get("verdict") != "findings":
                return None
            names = [n for n, e in registry.items() if _entry_path(e) == ep]
            return model_scan.acknowledge(names, path, rec)

        loop = asyncio.get_running_loop()
        try:
            ack = await loop.run_in_executor(get_plugin_executor(), _keep)
        except OSError as e:
            raise HTTPException(409, f"The model file cannot be read: {e}") from e
        if ack is None:
            raise HTTPException(409, "This model has no current integrity finding to keep; "
                                     "scan it again (localm scan).")
        return {"status": "kept", "model": req.model, "acknowledged_at": ack["at"]}

    @app.post("/api/models/adapters/attach", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_adapter_attach(req: AdapterAttachRequest):
        """GUI form of `localm adapter attach ADAPTER BASE --scale S`. A refusal
        (different architecture, not a GGUF chat base, invalid scale) is a 400
        carrying the registry's own message. `needs_reload` is true when BASE
        may be resident: adapters are applied when a model loads, so a loaded
        base keeps its previous adapters until it is unloaded and loaded again."""
        from localm.model_manager import AdapterError, attach_adapter
        registry = _require_registered(req.adapter)
        _require_registered(req.base, registry)
        previous = registry[req.adapter].get("base") if isinstance(registry[req.adapter], dict) else None
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(
                get_plugin_executor(), attach_adapter, req.adapter, req.base, req.scale)
        except AdapterError as e:
            raise HTTPException(400, str(e)) from e
        needs_reload = False
        for name in {req.base, previous}:
            if isinstance(name, str) and name in registry:
                engine = await loop.run_in_executor(
                    get_plugin_executor(), resident_engine, name, registry)
                needs_reload = needs_reload or engine is not None
        return {"status": "attached", "adapter": req.adapter, "base": req.base,
                "scale": req.scale, "needs_reload": needs_reload}

    @app.post("/api/models/adapters/detach", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_adapter_detach(req: AdapterDetachRequest):
        """GUI form of `localm adapter detach ADAPTER`; the adapter stays
        registered. 404 when it is not attached."""
        from localm.model_manager import detach_adapter
        registry = _require_registered(req.adapter)
        base = registry[req.adapter].get("base") if isinstance(registry[req.adapter], dict) else None
        loop = asyncio.get_running_loop()
        detached = await loop.run_in_executor(
            get_plugin_executor(), detach_adapter, req.adapter)
        if not detached:
            raise HTTPException(404, f"'{req.adapter}' is not an attached adapter")
        needs_reload = False
        if isinstance(base, str) and base in registry:
            engine = await loop.run_in_executor(
                get_plugin_executor(), resident_engine, base, registry)
            needs_reload = engine is not None
        return {"status": "detached", "adapter": req.adapter, "needs_reload": needs_reload}

    @app.post("/api/models/relocate", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_relocate(req: RelocateModelRequest, request: Request):
        """GUI form of `localm relocate MODEL NEW_PATH`: re-point a registered
        model's file after it was MOVED (the CLI's 'missing' row, mirrored here
        as `missing`/`last_path` on /api/models). Keeps the registration, and
        with it the aliases, source and sha256.

        require_fs_host, unconditionally: unlike a pull spec (which may name a
        remote HuggingFace repo), new_path here always names a location on the
        SERVER's own disk, the same capability class as /api/models/scan and
        /api/models/pull-comfy-source. Without that gate a models:write-only key
        (fs_access="none") could use the specific validation error below (does
        not exist / not a GGUF / not a HF dir) as an existence-and-validity
        oracle over the server's filesystem.

        new_path is rejected lexically (pathsafe.reject_unsafe_path_string)
        before anything touches the filesystem, and every filesystem call runs
        in the plugin executor, never on the event loop.
        """
        require_fs_host(request)
        _require_registered(req.model)
        from localm.plugins.gui.routes.admin import _network_drives_allowed
        try:
            pathsafe.reject_unsafe_path_string(
                req.new_path, reject_network_drives=not _network_drives_allowed())
        except ValueError as e:
            raise HTTPException(400, f"Invalid path: {e}") from e
        from localm.model_manager.registry import relocate_model, relocate_target

        def _do():
            p, reason = relocate_target(req.new_path)
            if p is None:
                return {"reason": reason}
            if not relocate_model(req.model, req.new_path):
                return {"reason": None}
            # .resolve() to match what relocate_model actually wrote (it resolves
            # its own, separately-computed `p` before saving), not the
            # pre-resolution path relocate_target returned above.
            return {"path": str(p.resolve())}

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(get_plugin_executor(), _do)
        if "path" not in result:
            raise HTTPException(400, result["reason"] or f"Could not relocate {req.model}")
        return {"status": "relocated", "model": req.model, "path": result["path"]}
