# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI model routes, inventory and runtime group: the registry listing, the
ComfyUI folder scan, plugin model roles, curated pull shortcuts, load/unload,
the embedder warm-up, the VRAM estimate and the GPU list."""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request

from localm import scopes
from localm.debuglog import logger
from localm.inference._threadpool_timeout import (ThreadCallTimeout,
                                                  run_in_threadpool_bounded)
from localm.inference.load_lease import LoadBusyError
from localm.inference.http_server import (principal_id, require_fs_host,
                                          require_scope, unload_all_models,
                                          unload_one_model)
import localm.inference.http_server as _hs
from localm.executor import get_plugin_executor
from localm.plugins.gui.routes.models._context import (ModelRouteContext,
                                                       _require_registered,
                                                       resident_engine)
from localm.plugins.gui.web import (LoadModelRequest, ScanRequest,
                                    UnloadModelRequest)


def _adapter_maps(registry: dict, row_names: list) -> tuple:
    """Adapter facts for the model list, computed off the event loop.

    Returns ``(adapter_info, attached_to, resident)``: *adapter_info* maps each
    GGUF LoRA adapter's name to its ``adapter`` / ``base`` / ``scale`` row
    fields, *attached_to* maps each non-adapter row name to the adapters applied
    whenever it loads, as ``{"name", "file", "scale"}`` (an adapter attached to
    any registered name of the same model file counts, and one adapter file
    counts once), and *resident* maps each of those row names to the loaded
    engine that runs its file under any name."""
    from pathlib import Path as _P

    from localm.model_manager import (list_adapters, names_same_model)
    adapters = list_adapters(reg=registry)
    adapter_info: dict = {}
    for a in adapters:
        info = {"adapter": True, "adapter_file": _P(str(a["path"])).name}
        if a["base"]:
            info["base"] = a["base"]
            info["base_registered"] = a["base"] in registry
            if a["scale"] is not None:
                info["scale"] = a["scale"]
        adapter_info[a["name"]] = info
    attached_to: dict = {}
    seen: dict = {}
    for a in adapters:
        if not a["base"]:
            continue
        for name in row_names:
            if name in adapter_info or a["path"] in seen.get(name, ()):
                continue
            if name == a["base"] or names_same_model(name, a["base"], registry):
                seen.setdefault(name, set()).add(a["path"])
                attached_to.setdefault(name, []).append(
                    {"name": a["name"], "file": _P(str(a["path"])).name,
                     "scale": a["scale"]})
    resident = {name: resident_engine(name, registry) for name in attached_to}
    return adapter_info, attached_to, resident


def _conversion_question(name: str, entry):
    """The load answer asking how to convert the model *name*, or None when its
    weights load as they are."""
    from localm.model_manager import _entry_path, gguf_repack

    path = _entry_path(entry) if isinstance(entry, dict) else None
    if path is None or not gguf_repack.needs_conversion(Path(path)):
        return None
    return {"status": "confirm_required", "reason": "needs_conversion", "model": name,
            "detail": gguf_repack.needs_conversion_message(Path(path), name)}


def register(app: FastAPI, context: ModelRouteContext) -> None:
    active_model = context.active_model
    switch_model = context.switch_model
    jobs = context.jobs

    async def _short_list() -> dict:
        """``GET /api/models`` for a caller that may chat but not list models: the
        model that answers it, and nothing about the others."""
        row = await _hs.model_in_use()
        current = active_model()
        out = {"models": [{**row, "model_type": "llm"}] if row else [],
               "active": current, "limited": True}
        engine = _hs._engines.get(current) if current else None
        loading = _hs._switch_loading or (
            current if getattr(engine, "loading", False) is True else "")
        if loading:
            out["loading"] = loading
        if row and not current:
            out["resumable"] = row["name"]
        return out

    @app.get("/api/models", dependencies=[
        Depends(_hs.require_any_scope(scopes.MODELS_READ, scopes.CHAT))])
    async def gui_models(request: Request, type: str = ""):
        if not _hs.caller_grants(request, scopes.MODELS_READ):
            return await _short_list()
        # The annotation stays a builtin so FastAPI can resolve the forward-ref
        # this module's ``from __future__ import annotations`` produces. "" is the
        # no-filter sentinel, as on the sibling routes.
        from localm.config import load_registry
        from localm.model_manager import _entry_path
        from localm.model_manager import has_recorded_model_type as _has_recorded_model_type
        from localm.model_manager import model_vision_capability as _mvc
        from localm.model_manager import capabilities as _caps
        from localm.inference.backends.hf import uses_transformers_classes as _uses_transformers_classes
        from localm.model_manager import model_packages as _mpk
        from localm.model_manager.registry import entry_is_reranker as _entry_is_reranker
        from localm.model_manager import model_scan as _model_scan
        from localm.model_manager import gguf_repack as _repack
        registry = load_registry()
        _hs.prune_removed_models(registry)
        await asyncio.get_running_loop().run_in_executor(
            get_plugin_executor(), _hs.offer_found_models, app, registry)
        current = active_model()
        # Rows whose folder ships code that does not run: the load uses transformers' classes.
        own_code_off: set = set()
        # Fetched once, off the event loop, before the row loop below: loaded_path()
        # blocks on embedder._LOCK, which get_embedder holds for the whole duration
        # of an IsolatedEmbedder load. The embedder's path cannot change mid-request,
        # so one fetch serves every row's comparison below.
        from localm.inference import embedder as _embedder_mod
        loop = asyncio.get_running_loop()
        emb_path = await loop.run_in_executor(get_plugin_executor(), _embedder_mod.loaded_path)
        # The resident reranker is read the same way: reranker_info() takes the
        # reranker lock, which a load holds for its whole duration.
        from localm.inference import reranker as _reranker_mod
        rer_info = await loop.run_in_executor(get_plugin_executor(), _reranker_mod.reranker_info)
        from localm.inference import speech as _speech_mod
        tts_info = await loop.run_in_executor(get_plugin_executor(), _speech_mod.speech_info)
        resident_paths = [p for p in (emb_path, rer_info["path"] if rer_info else None,
                                      tts_info["path"] if tts_info else None) if p]
        rows = []
        for name, entry in sorted(registry.items()):
            epath = _entry_path(entry)
            if epath is None:
                # Malformed registry entry (non-dict, or a null / non-string / empty
                # path, or one carrying a '..' component). Skip it so one bad row
                # never 500s the whole Models page.
                logger.debug("skipping malformed registry entry %r in /api/models", name)
                continue
            mtype = str(entry.get("model_type", "llm"))
            if type and mtype != type:
                continue
            rows.append((name, entry, mtype, epath))

        # Stat and resolve every row's registry-supplied path in ONE executor hop,
        # off the event loop, then build the response on the loop from its results.
        # The embedder's and the reranker's own paths are resolved in the same hop
        # for the identity comparison below.
        def _probe_rows() -> tuple:
            sizes: dict = {}
            mtimes: dict = {}
            # True when the entry has no file on disk - distinct from sizes[ep] is
            # None, which is also true for a healthy HF model directory. Populated
            # from the same stat() below, not a second filesystem call.
            missing: dict = {}
            resolved: dict = {}
            # Keyed by NAME, not by path: two aliases can share one path, but
            # model_vision_capability() is looked up per registered name.
            vision: dict = {}
            audio: dict = {}
            # Trained context window and tool-call support per NAME, as the
            # routing capability readers report them (None = not inspected).
            context_len: dict = {}
            tool_use: dict = {}
            # One projector listing per FOLDER for this request, not per row. Scoped
            # to this call, so a projector added to a folder shows up on the next
            # refresh.
            vision_dirs: dict = {}
            # Packages a Hugging Face folder's own code needs that this install
            # lacks, per NAME; only rows that need some are present.
            packages: dict = {}
            # Names of the embedding-type rows that are rerankers.
            rerankers: set = set()
            # The integrity-scan state per NAME (model_scan.integrity_summary),
            # absent for a model the scan does not cover.
            integrity: dict = {}
            conversion: dict = {}
            scan_problem: dict = {}
            load_warnings: dict = {}
            # The per-row resolve() has exactly one consumer, the resident-model
            # identity comparison below, so it is skipped entirely when neither an
            # embedder nor a reranker is loaded.
            resident_resolved: set = set()
            for resident_path in resident_paths:
                try:
                    resident_resolved.add(Path(resident_path).resolve())
                except (OSError, ValueError):
                    pass
            for _n, _e, _m, ep in rows:
                p = Path(ep)
                # In THIS hop, never on the loop: model_vision_capability() stats the
                # path, may glob the folder for an mmproj sibling, and may read a
                # small JSON. Not short-circuited on a failed stat: an entry with a
                # recorded, present projector answers True even when the model file
                # itself is unreachable.
                vision[_n] = _mvc(_n, reg=registry, dir_cache=vision_dirs)
                audio[_n] = _caps.model_capability(_n, _caps.AUDIO, reg=registry,
                                                   dir_cache=vision_dirs)
                context_len[_n] = _caps.model_context_length(_n, reg=registry)
                tool_use[_n] = _caps.model_tool_use_capability(_n, reg=registry)
                if _m == "embedding" and _entry_is_reranker(_n, _e):
                    rerankers.add(_n)
                try:
                    summary = _model_scan.integrity_summary(_e, p)
                except Exception:  # noqa: BLE001 - a record that cannot be read lists as unreadable.
                    logger.warning("could not read the integrity record of %s", _n,
                                   exc_info=True)
                    summary = {"state": _model_scan.STATE_UNREADABLE}
                if summary is not None:
                    integrity[_n] = summary
                    problem = _model_scan.problem_state(summary)
                    if problem is not None:
                        scan_problem[_n] = problem[0]
                        warning = _model_scan.pick_warning(_e, p, _n, page=True)
                        if warning:
                            load_warnings[_n] = warning
                if p.suffix.lower() == ".gguf" and _repack.needs_conversion(p):
                    conversion[_n] = "needed"
                if p.is_dir():
                    if _uses_transformers_classes(str(p)):
                        own_code_off.add(_n)
                    try:
                        state = _mpk.folder_state(p)
                    except (OSError, ValueError, RecursionError):
                        logger.debug("could not check the packages of %s", ep, exc_info=True)
                    else:
                        if state.missing:
                            packages[_n] = state.as_dict()
                # ONE stat() for both size and mtime. mtime is recorded for a
                # directory too (an HF model dir); size stays None for a directory.
                try:
                    st_res = p.stat()
                    sizes[ep] = st_res.st_size if stat.S_ISREG(st_res.st_mode) else None
                    mtimes[ep] = st_res.st_mtime
                    missing[ep] = False
                except (OSError, ValueError):
                    sizes[ep] = None
                    mtimes[ep] = None
                    missing[ep] = True
                if not resident_resolved:
                    continue
                try:
                    resolved[ep] = p.resolve()
                except (OSError, ValueError):
                    resolved[ep] = None
            return (sizes, mtimes, missing, resolved, resident_resolved, vision,
                    context_len, tool_use, audio, packages, rerankers, integrity,
                    scan_problem, load_warnings, conversion)

        (sizes, mtimes, missing_flags, resolved_paths, resident_resolved, vision_caps,
         context_lens, tool_caps, audio_caps, package_needs,
         reranker_names, integrity_results, scan_problems,
         load_warnings, conversions) = await loop.run_in_executor(
            get_plugin_executor(), _probe_rows)

        adapter_info, attached_to, resident = await loop.run_in_executor(
            get_plugin_executor(), _adapter_maps, registry,
            [name for name, _e, _m, _p in rows])

        show_path = _hs.path_formatter(request)
        models = []
        for name, entry, mtype, epath in rows:
            size = sizes.get(epath)
            mtime = mtimes.get(epath)
            engine = _hs._engines.get(name)
            loaded = engine.loaded if engine is not None else False
            # A registered model can also be the shared EMBEDDING model (get_embedder())
            # or the resident RERANKER (get_reranker()) - lifecycles separate from
            # _engines, so they never show up above. Recognised by resolved PATH, so
            # this row's loaded status and its per-row Unload control reflect them.
            if not loaded and resident_resolved:
                row_resolved = resolved_paths.get(epath)
                loaded = row_resolved is not None and row_resolved in resident_resolved
            row_out = {
                "name": name,
                "model_id": entry.get("id") if isinstance(entry.get("id"), str) else "",
                "former_names": [n for n in (entry.get("former_names") or [])
                                 if isinstance(n, str)],
                "source": str(entry.get("source", "")),
                "size_bytes": size,
                "mtime": mtime,
                "active": name == current,
                # Independent of "active": a model can be resident in VRAM (loaded)
                # without being the one currently serving requests.
                "loaded": loaded,
                "model_type": mtype,
                # entry.get(...) with no default: a model registered before these
                # fields existed has neither key, and that reaches the client as
                # None (unknown) rather than as 0 experts / no architecture.
                "architecture": entry.get("architecture"),
                "expert_count": entry.get("expert_count"),
            }
            if entry.get("part_of"):
                row_out["part_of"] = str(entry["part_of"])
            # Present only on a reranker row.
            if name in reranker_names:
                row_out["reranker"] = True
            # Vision capability as true / false / KEY ABSENT. It is measured from the
            # model's own files on every request, so a model on an unmounted drive or
            # a dead UNC share yields no evidence and the key is omitted. A client
            # renders a pill for true, nothing for false, and nothing for unknown.
            _vis = vision_caps.get(name)
            if _vis is not None:
                row_out["vision"] = _vis
            if entry.get("revision"):
                row_out["revision"] = str(entry["revision"])
            # Audio input capability in the same true / false / KEY ABSENT shape.
            if audio_caps.get(name) is not None:
                row_out["audio_input"] = audio_caps[name]
            # Same true / false / KEY ABSENT shape for the other two routing
            # capabilities: the trained context window and tool-call support.
            # Present only when the model's own code needs packages this install
            # lacks: their names, the ones localm can add, and whether adding them
            # is all the model needs.
            if name in package_needs:
                row_out["packages"] = package_needs[name]
            # Present only when the folder ships code that does not run.
            if name in own_code_off:
                row_out["own_code_off"] = True
            # Present for every model the integrity scan covers.
            if name in integrity_results:
                row_out["integrity"] = _model_scan.scrub_summary(
                    integrity_results[name], show_path)
            if name in scan_problems:
                row_out["scan_problem"] = scan_problems[name]
            if name in load_warnings:
                row_out["load_warning"] = show_path(load_warnings[name])
            # "needed" for a model llama.cpp cannot read until it is converted.
            if name in conversions:
                row_out["conversion"] = conversions[name]
            if context_lens.get(name) is not None:
                row_out["context_length"] = context_lens[name]
            if tool_caps.get(name) is not None:
                row_out["tool_use"] = tool_caps[name]
            # "model_type" above defaults a missing key to "llm" so a legacy entry
            # that predates the field stays selectable for the ?type=llm chat picker.
            # This flag marks that default as a guess rather than a recorded fact,
            # and is emitted only for an entry with no usable recorded type.
            if not _has_recorded_model_type(entry):
                row_out["model_type_recorded"] = False
            # Emitted only on a missing row. `last_path` is the registry's own path
            # string, which gives the GUI relocate control a starting point;
            # path-scrubbed for a caller other than the local operator.
            if missing_flags.get(epath):
                row_out["missing"] = True
                row_out["last_path"] = show_path(epath)
            if name in adapter_info:
                row_out.update(adapter_info[name])
            elif attached_to.get(name):
                row_out["adapters"] = attached_to[name]
                live = engine if loaded else resident.get(name)
                if live is not None and not loaded:
                    row_out["adapter_resident"] = True
                applied = getattr(live, "applied_adapters", None) if live is not None else None
                if isinstance(applied, list):
                    row_out["applied_adapters"] = applied
            elif loaded and engine is not None:
                applied = getattr(engine, "applied_adapters", None)
                if isinstance(applied, list) and applied:
                    row_out["applied_adapters"] = applied
            models.append(row_out)
        from localm.config import load_config as _load_cfg
        cfg = _load_cfg()
        out = {"models": models, "active": current,
               "show_scan_marks": cfg.get("models_show_scan_marks") is True,
               "show_unsafe_flag": cfg.get("models_show_unsafe_flag", True) is not False}
        loading = _hs._switch_loading
        if not loading and current:
            engine_now = _hs._engines.get(current)
            if getattr(engine_now, "loading", False) is True:
                loading = current
        if loading:
            out["loading"] = loading
        # Models this instance answers through a peer instance on the same
        # machine, keyed by name (see localm.peer_routing).
        from localm import peer_routing
        routes = peer_routing.list_routes()
        if routes:
            out["peer_routes"] = routes
        # The model an UNNAMED request would resolve to when none is currently
        # active: after an idle-unload the Engine stays in _engines for lazy reload
        # and _last_active_model_name records its name, so the next chat message
        # reloads it. Emitted only when there is no active model and a resumable one
        # exists, so a client can tell that state apart from "no model at all"
        # (both report active == "").
        if not current:
            resumable = _hs._resolve_unnamed_model_name()
            if resumable:
                out["resumable"] = resumable
        # The multi-GPU split distribution the ACTIVE model's load applied
        # (GgufBackend.applied_gpu_split - auto free-VRAM-proportional, pinned, or
        # the equal fallback), for the sidebar's loaded-model status. Absent when
        # there is no active engine, no split, or a backend that records none.
        active_engine = _hs._engines.get(current) if current else None
        split = getattr(getattr(active_engine, "_backend", None),
                        "applied_gpu_split", None)
        if split:
            out["active_gpu_split"] = split
        else:
            card = await loop.run_in_executor(get_plugin_executor(), _hs.loaded_card, current)
            if card is not None:
                out["active_gpu"] = card
        return out

    @app.post("/api/models/scan", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def gui_scan_models(request: Request, req: ScanRequest | None = None):
        """Scan for ComfyUI models and register what it finds. An explicit
        `workdir` is a one-off scan of an arbitrary folder for the guided
        Import-from-ComfyUI flow (never written back to config); with no
        `workdir` (a bodyless POST, or an explicit `{}`) it
        scans whatever `comfy_workdir` is configured. `dry_run` previews
        per-type counts and registers nothing, and stays synchronous (its
        directory walk has no honest total to report progress against - see
        scan_comfy_models's progress_cb docstring).

        A REAL scan (`dry_run` false or absent) runs as a background job
        instead, exactly like a model pull: this returns `{"job_id": ...}`
        immediately and the registration loop reports "registering model N of
        M" via Job.progress() as it goes. GET /api/jobs/{id}/events streams
        it; the final progress event before "end" carries added/skipped/method.

        BOTH forms require `require_fs_host`, called BEFORE either branch below
        so its 403 propagates as-is instead of becoming a generic 500. Either
        one walks a host directory and writes the resulting absolute paths into
        registry.json, a capability equivalent to the host file/folder browser
        (/api/fs/dirs), so a MODELS_WRITE-only key that lacks host filesystem
        access must not reach it. Scanning is authorised by host filesystem
        reach, never by where the folder name came from: `comfy_workdir` being
        admin_only is not what enforces this, this route's own require_fs_host
        is."""
        from localm.model_manager.scan import preview_comfy_models, scan_comfy_models
        import asyncio
        from functools import partial
        require_fs_host(request)
        workdir = req.workdir if req else None
        dry_run = bool(req and req.dry_run)
        if dry_run:
            loop = asyncio.get_running_loop()
            try:
                res = await loop.run_in_executor(
                    get_plugin_executor(), partial(preview_comfy_models, workdir=workdir))
                return {
                    "dry_run": True,
                    "method": res.method,
                    "counts": res.counts,
                    "already_registered": res.already_registered,
                    "total_new": sum(res.counts.values()),
                }
            except Exception as e:
                raise HTTPException(500, f"Scan failed: {e}") from e

        def _run_scan(job):
            job.push({"type": "line", "text": "Scanning ComfyUI model folders..."})

            def _cb(done, total, name):
                job.progress(phase="registering", done=done, total=total,
                            unit="models", name=name)

            try:
                res = scan_comfy_models(workdir=workdir, progress_cb=_cb)
            except Exception as e:
                job.push({"type": "line", "text": f"Scan failed: {e}"})
                return False
            job.push({"type": "line", "text":
                     f"Added {res.added} models, skipped {res.skipped} existing."})
            total = res.added + res.skipped
            job.progress(phase="done", done=total, total=total, unit="models",
                        added=res.added, skipped=res.skipped, method=res.method)
            return True

        job = jobs.start_fn("model-scan", _run_scan, owner=principal_id(request))
        return {"job_id": job.id}

    @app.get("/api/models/roles", dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def gui_model_roles(request: Request):
        manager = getattr(request.app.state, "plugin_manager", None)
        if manager is None:
            return {"roles": []}
        return {"roles": manager.get_all_model_roles()}

    @app.get("/api/models/shortcuts", dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def gui_model_shortcuts():
        """Curated `localm pull <alias>` aliases (MODEL_SHORTCUTS), for the
        Add-a-model dialog's shortcut picker. A fixed local list, not a HuggingFace
        query, so unlike /api/discover/search this needs no network call and works
        under net_mode=off - the pull path already resolves an alias typed into
        pull-spec (resolve_spec()); this just makes the alias keyspace discoverable
        instead of requiring the user to already know it from the CLI docs."""
        from localm.model_manager import MODEL_SHORTCUTS, _SHORTCUT_SIZES
        return {
            "shortcuts": [
                {"alias": alias, "spec": spec, "size": _SHORTCUT_SIZES.get(alias, "")}
                for alias, spec in MODEL_SHORTCUTS.items()
            ]
        }

    @app.post("/api/models/load", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def gui_load_model(req: LoadModelRequest, request: Request):
        from localm.model_manager.registry import (chat_load_refusal_off_loop,
                                                   embedding_load_prompt,
                                                   set_model_type)
        registry = _require_registered(req.model)
        entry = registry.get(req.model)
        if isinstance(entry, dict) and entry.get("model_type") == "embedding":
            loop = asyncio.get_running_loop()
            if not req.as_chat:
                detail = await loop.run_in_executor(
                    None, embedding_load_prompt, req.model, entry)
                return {"status": "confirm_required", "reason": "not_chat_model",
                        "model": req.model, "detail": detail}
            if not await loop.run_in_executor(
                    None, set_model_type, req.model, "llm"):
                raise HTTPException(500, f"Could not mark {req.model} as a chat model")
        else:
            refusal = await chat_load_refusal_off_loop(req.model, registry)
            if refusal is not None:
                raise HTTPException(422, refusal)
            asked = await asyncio.get_running_loop().run_in_executor(
                None, _conversion_question, req.model, registry.get(req.model))
            if asked is not None:
                return asked
        # Route every switch through the coordinator so a new selection preempts an
        # in-flight load instead of queuing behind it. The coordinator returns the
        # authoritative status: loaded, already_active, superseded (a newer
        # selection took over), or cancelled (aborted for any other reason) -
        # none of these is an error.
        # force, activate, keep_others and ram_ok are passed only when they differ from
        # their defaults, so a single-argument switch_model callable keeps working.
        options = {}
        if req.force:
            options["force"] = True
        if not req.activate:
            options["activate"] = False
        if req.keep_others:
            options = {"keep_others": True, **({"activate": False} if not req.activate else {})}
        if req.ram_ok:
            options["ram_ok"] = True
        try:
            result = await switch_model(req.model, **options)
        except HTTPException:
            raise
        except LoadBusyError as e:
            raise HTTPException(503, str(e), headers={"Retry-After": str(e.retry_after_s)}) from e
        except Exception as e:
            raise HTTPException(500, f"Failed to load {req.model}: {e}") from e
        # A switch_model that does not report a status (a minimal/legacy callable)
        # still counts as a successful load of the requested model.
        return (_hs.answer_for(request, result) if result is not None
                else {"status": "loaded", "model": req.model})

    @app.post("/api/models/unload", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def gui_unload_model(req: UnloadModelRequest, request: Request):
        """Release model(s) from GPU/CPU memory. With no `model` (or an empty
        POST body), unloads everything - the GUI's global "Unload all"
        button, which also stops this server's idle native media runtimes
        (``unload_all_models(media=True)``). With `model` set, unloads only
        that one, leaving any other loaded models untouched - the GUI's
        per-row Unload button."""
        from localm.inference.http_server import user_unloads
        user_unloads(req.model or None)
        if req.model:
            _require_registered(req.model)
            return _hs.answer_for(request, await unload_one_model(req.model, force=req.force))
        return _hs.answer_for(request, await unload_all_models(force=req.force, media=True))

    @app.post("/api/embedding/warmup",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def embedding_warmup(request: Request):
        """Load the shared embedder NOW, from an explicit user action, instead of
        the first real /v1/embeddings / memory-consolidate / RAG-recall call
        paying the cost. ``localm setup-embeddings`` only pre-fetches the file
        and never warms the singleton, and a restart resets it.

        Reports coarse PARENT-side stage events only; the isolated embedder
        child's own load/embed IPC protocol is untouched. Uses the same
        JobManager/SSE mechanism as model pull/remove."""
        from localm.inference.embedder import (PEEK_TIMEOUT_S, get_embedder,
                                               last_error, loaded_dim)
        # Off the event loop: loaded_dim() takes embedder._LOCK, and get_embedder
        # holds that same lock across an entire IsolatedEmbedder construction (a
        # process spawn plus a native model load, ceiling 300s).
        try:
            already = await run_in_threadpool_bounded(
                loaded_dim, timeout=PEEK_TIMEOUT_S)
        except ThreadCallTimeout:
            # The budget expiring means a load is holding _LOCK right now, so nothing
            # is loaded yet. Fall through and start a job that attaches to that
            # load's result.
            already = None
        if already is not None:
            def _already_warm(job):
                job.push({"type": "line",
                         "text": f"Already warm ({already}-dim)."})
                return True
            job = jobs.start_fn("embedding-warmup", _already_warm,
                                owner=principal_id(request))
            return {"job_id": job.id}

        def _warm(job):
            emb = get_embedder(
                on_progress=lambda msg: job.push({"type": "line", "text": msg}))
            if emb is None:
                why = last_error() or "no embedding model is configured"
                job.push({"type": "line",
                         "text": f"Could not warm up the embedder: {why}"})
                return False
            return True

        job = jobs.start_fn("embedding-warmup", _warm, owner=principal_id(request))
        return {"job_id": job.id}

    @app.get("/api/vram-estimate", dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def vram_estimate(model: str = "", n_ctx: int = 4096, n_gpu_layers: int = 99,
                            measure: bool = False):
        """Approximate VRAM needed to load *model* (defaults to the active one)
        at the given context (held to the window the model was trained for) +
        GPU-offload, vs free/total VRAM. Powers the live
        readout under the Settings performance sliders. 'approximate' unless
        the figures are the runtime's own for this load (``measured``): those
        are used when already read for this model file and these settings, and
        with *measure* read now (a model handle is loaded once per file and
        settings, then each new context is a small read).

        When *model* is loaded, ``held`` is the VRAM its current load is
        estimated to hold (its GPU layers, the KV cache of its live context
        when that is in VRAM, and the overhead), ``available`` is ``free +
        held`` and ``fits`` compares ``needed`` with ``available``: a reload at
        the new settings frees what the current load holds first. Both are
        None when nothing is loaded for *model*, or ``free`` is unknown.

        ``loading`` is True while *model*'s load is in flight. ``held``,
        ``available`` and ``fits`` are then None: the free reading already
        excludes part of that load."""
        from localm.config import load_config, load_registry
        from localm.discover import vram_capacity_joined
        from localm.inference.engine import _is_gguf
        from localm.model_meta import cached_n_layers
        from localm.model_manager import _entry_path
        from localm.model_manager.gguf import (
            gguf_architecture, gguf_file_bytes, gguf_input_layer_bytes,
            gguf_is_diffusion_architecture, gguf_kv_bytes_per_token,
            gguf_moe_pinned_expert_bytes)
        from localm.sysstats import estimate_vram
        name = model or active_model()
        model_bytes = 0
        n_layers = None
        kv_bytes_per_token = 0
        moe_pinned_bytes = 0
        input_layer_bytes = 0
        keeps_kv = True
        # n_cpu_moe and kv_cache_type have no GUI slider of their own (unlike n_ctx /
        # n_gpu_layers, which the caller sends as the sliders' live positions), so
        # they are read from the saved config.
        from localm.kv_cache import resolve_kv_cache_type
        cfg = load_config()
        n_cpu_moe = int(cfg.get("n_cpu_moe") or 0)
        kv_cache_type = resolve_kv_cache_type(cfg)
        running = _hs._engines.get(name) if name else None
        loading = getattr(running, "loading", False) is True
        if loading or not (running is not None and getattr(running, "loaded", False)
                and getattr(running, "unloading", False) is not True):
            running = None
        held_placement = (getattr(running, "gpu_placement", None)
                          if running is not None else None)
        held_context = (getattr(running, "live_context", None)
                        if running is not None else None)
        held_sizing = (getattr(running, "gpu_sizing", None)
                       if running is not None else None)
        held_kv_type = (getattr(running, "kv_cache_type", None)
                        if running is not None else None)
        if not isinstance(held_kv_type, str):
            held_kv_type = None
        held_cpu_moe = int((held_sizing or {}).get("n_cpu_moe") or 0)
        held_ubatch = int((held_sizing or {}).get("n_ubatch") or 0)
        held_moe_pinned = 0
        # _entry_path returns None for a malformed entry (non-dict, or a null /
        # non-string / empty path). The guard below is except OSError and would not
        # catch the AttributeError / TypeError such an entry raises; model_bytes
        # stays 0, which is still a valid estimate.
        entry = load_registry().get(name)
        epath = _entry_path(entry)
        # expert_count == 0 is a confirmed dense model, so the tensor-info re-parse
        # below is skipped: _apply_cpu_moe's own dense-model guard would find nothing
        # anyway. None (not backfilled, or an unreadable header) and any non-zero
        # count both still need the real read, which yields the byte size this
        # estimate needs.
        known_dense = isinstance(entry, dict) and entry.get("expert_count") == 0
        if epath is not None:
            # Off the event loop: the path comes out of registry.json, so stat() is a
            # blocking syscall on a value this handler did not choose. The GGUF header
            # read for the KV-shape probe below rides the same executor call.
            def _measure(ep: str):
                try:
                    p = Path(ep)
                    if p.is_file():
                        # A prior load caches the model's true layer count, so a
                        # partial-offload estimate (n_gpu_layers < 99) scales by
                        # real layers instead of the /99 sentinel fallback.
                        kv_bpt = 0
                        try:
                            kv_bpt = int(gguf_kv_bytes_per_token(p))
                        except Exception as exc:  # contracted not to raise - surface if it does
                            logger.debug(
                                "gguf KV-shape probe failed (%s) for %s; the VRAM "
                                "estimate falls back to the size-class heuristic",
                                type(exc).__name__, ep)
                        # Unconditional, unlike the MoE probe below: llama.cpp
                        # pins the input layer to the CPU for every load, dense
                        # or MoE, n_cpu_moe set or not.
                        input_bytes = 0
                        try:
                            input_bytes = int(gguf_input_layer_bytes(p) or 0)
                        except Exception as exc:  # contracted not to raise - surface if it does
                            logger.debug(
                                "gguf input-layer probe failed (%s) for %s; "
                                "the VRAM estimate charges the input layer",
                                type(exc).__name__, ep)
                        moe_pinned = 0
                        if n_cpu_moe > 0 and not known_dense:
                            try:
                                moe_pinned = int(gguf_moe_pinned_expert_bytes(
                                    p, n_cpu_moe) or 0)
                            except Exception as exc:  # contracted not to raise - surface if it does
                                logger.debug(
                                    "gguf MoE expert-byte probe failed (%s) for "
                                    "%s; the VRAM estimate charges the whole "
                                    "file (today's behavior)",
                                    type(exc).__name__, ep)
                        held_pinned = moe_pinned
                        if held_cpu_moe != n_cpu_moe:
                            held_pinned = 0
                            if held_cpu_moe > 0 and not known_dense:
                                try:
                                    held_pinned = int(gguf_moe_pinned_expert_bytes(
                                        p, held_cpu_moe) or 0)
                                except Exception as exc:  # contracted not to raise - surface if it does
                                    logger.debug(
                                        "gguf MoE expert-byte probe failed (%s) for "
                                        "%s; the running load's estimate charges "
                                        "the whole file", type(exc).__name__, ep)
                        kv = not gguf_is_diffusion_architecture(gguf_architecture(p))
                        return (gguf_file_bytes(p) or p.stat().st_size,
                                cached_n_layers(str(p)), kv_bpt,
                                moe_pinned, input_bytes, kv, held_pinned)
                except (OSError, ValueError):
                    pass
                return (model_bytes, n_layers, kv_bytes_per_token,
                        moe_pinned_bytes, input_layer_bytes, keeps_kv, held_moe_pinned)

            (model_bytes, n_layers, kv_bytes_per_token, moe_pinned_bytes,
             input_layer_bytes, keeps_kv,
             held_moe_pinned) = await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), _measure, epath)
            from localm.inference.engine import held_to_training
            n_ctx = await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), held_to_training, n_ctx, epath)
        est = estimate_vram(model_bytes, n_ctx, n_gpu_layers, n_layers=n_layers,
                            kv_bytes_per_token=kv_bytes_per_token,
                            moe_pinned_bytes=moe_pinned_bytes,
                            input_layer_bytes=input_layer_bytes,
                            keeps_kv=keeps_kv, kv_cache_type=kv_cache_type)
        # vram_capacity() -> list_gpus() probes the GPU driver; keep it off the event
        # loop so a stats read never stalls the WebUI. return_status=True so a stale
        # (timed-out) or process-blind free reading is not weighed as current. When
        # the reading is untrusted, free is withheld (fits -> None) and the UI shows
        # "free VRAM unknown".
        from localm.sysstats import _vram_reading_trusted
        loop = asyncio.get_running_loop()
        info, status = await loop.run_in_executor(
            get_plugin_executor(),
            lambda: vram_capacity_joined(llama=epath is not None and _is_gguf(str(epath)), ask=False))
        total = info.get("total")
        free = info.get("free") if _vram_reading_trusted(info, status) else None
        if isinstance(free, int) and isinstance(total, int):
            from localm.inference.backends.llamacpp._sizing import VramSizingMixin
            free = await loop.run_in_executor(
                get_plugin_executor(), VramSizingMixin._within_idle_cap, free, total)
        held = None
        live_ctx = offloaded = 0
        if isinstance(held_placement, dict) and model_bytes > 0:
            offloaded = held_placement.get("gpu_layers_offloaded")
            layers_total = held_placement.get("gpu_layers_total")
            live_ctx = 0
            if isinstance(held_context, dict) and held_context.get("kv_in_vram"):
                live_ctx = int(held_context.get("n_ctx") or 0)
            if isinstance(offloaded, int) and isinstance(layers_total, int) and layers_total > 0:
                held = estimate_vram(model_bytes, live_ctx, offloaded, n_layers=layers_total,
                                     kv_bytes_per_token=kv_bytes_per_token,
                                     moe_pinned_bytes=held_moe_pinned,
                                     input_layer_bytes=input_layer_bytes,
                                     keeps_kv=keeps_kv,
                                     kv_cache_type=held_kv_type)["needed"]
        measured = None
        if epath is not None and model_bytes > 0 and keeps_kv:
            from localm.inference.backends.llamacpp._measured import estimate_for_file
            # The plan is made against the card as a reload finds it: what is
            # free plus what the running model holds.
            plan_free = (free + (held or 0)) if isinstance(free, int) else None
            measured = await loop.run_in_executor(
                get_plugin_executor(),
                lambda: estimate_for_file(epath, n_ctx, n_gpu_layers, n_cpu_moe,
                                          measure=measure, free=plan_free,
                                          total=total))
            if measured is not None:
                est = measured
                if held is not None:
                    held_measured = await loop.run_in_executor(
                        get_plugin_executor(),
                        lambda: estimate_for_file(epath, live_ctx or 512, int(offloaded or 0),
                                                  held_cpu_moe, measure=False,
                                                  n_ubatch=held_ubatch))
                    if held_measured is not None:
                        held = held_measured["needed"]
        available = (free + held) if isinstance(free, int) and held is not None else None
        budget = available if available is not None else free
        fits = (est["needed"] <= budget) if isinstance(budget, int) and not loading else None
        if not name:
            return {"model": "", "model_bytes": 0, **est, "free": free, "held": None,
                    "available": None, "total": total, "fits": None,
                    "loading": False, "approximate": True, "no_model": True,
                    "note": "No model is selected: name one with ?model= or load one."}
        return {"model": name, "model_bytes": model_bytes, **est,
                "free": free, "held": held if isinstance(free, int) else None,
                "available": available, "total": total, "fits": fits,
                "loading": loading, "approximate": measured is None,
                "measured": measured is not None}

    @app.get("/api/gpus", dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def gui_gpus():
        """Every GPU device visible right now, plus the currently configured
        main GPU index and multi-GPU split indices. Powers the Settings > Model >
        Main GPU selector and Settings > Model > Split across GPUs checkboxes
        (both hidden/disabled when only one device is detected).

        ``probe_status`` tells the consumer whether ``gpus`` is a FRESH reading
        (``ok`` - an empty list then genuinely means no GPU) or an inconclusive
        one (``timeout``/``busy`` - the driver was wedged or contended, and
        ``gpus`` is a frozen last-known-good or []), so a timed-out probe is
        distinguishable from a GPU-less box.

        ``index_space`` is ``"native"`` when the ``gpus`` indices are the ones
        a MODEL LOAD consumes rather than list_gpus()'s torch/nvidia-smi
        numbering - see the opaque-index-space branch below (vulkan or sycl);
        the client labels the numbering accordingly. It is ``"nvidia-smi"``
        when the reading is in nvidia-smi's own numbering on a box where torch
        numbers the GPUs (discover._nvidia_smi_numbering), so the indices are
        not the ones main_gpu_index / gpu_split_indices use; the client locks
        its GPU choices then. Absent otherwise. A card the installed llama.cpp cannot
        compute on carries ``left_out``: ``"code"`` or ``"driver"``, as the start of the server
        or the last load found it (``discover.left_out_cards``). That
        is llama.cpp's own device list,
        NOT the raw ggml registry order: integrated GPUs and accelerators are
        dropped and the rest renumbered before they get here
        (discover._llama_visible_devices). These numbers are written straight
        into main_gpu_index / gpu_split_indices."""
        from localm.config import load_config
        from localm.discover import GPU_PROBE_OK
        # The reads below probe the GPU driver (or spawn the probe daemon); offload
        # them so a wedged or slow driver never blocks the event loop.
        # wait_for_inflight joins an in-flight probe instead of bouncing off it with
        # an instant BUSY + [].
        loop = asyncio.get_running_loop()

        def _read_devices():
            # Native-first on a build whose GPU index space is opaque to list_gpus()
            # (vulkan or sycl - see discover._native_gpu_index_space_is_opaque): these
            # selectors write indices the LOADER consumes, and on such a build those
            # live in the native backend's own index space, which list_gpus()
            # (torch.cuda / nvidia-smi) can neither see nor order. The native registry
            # is read via the crash-isolated probe daemon, and a completed read is a
            # conclusive probe (GPU_PROBE_OK). Falls back to list_gpus(), with no
            # index_space claim, when the daemon or registry cannot answer (None).
            from localm.discover import (
                _native_gpu_index_space_is_opaque, list_gpus, native_gpu_devices, settle_gpu_choice)
            settle_gpu_choice()
            if _native_gpu_index_space_is_opaque():
                native = native_gpu_devices()
                if native is not None:
                    return native, GPU_PROBE_OK, "native"
            gpus, probe_status = list_gpus(return_status=True, wait_for_inflight=True)
            return gpus, probe_status, None

        gpus, probe_status, index_space = await loop.run_in_executor(
            get_plugin_executor(), _read_devices)
        from localm.discover import GPU_NUMBERING_DRIVER, GPU_NUMBERING_NVIDIA_SMI, left_out_cards
        left = await loop.run_in_executor(get_plugin_executor(), left_out_cards, gpus)
        gpus = [dict(g, left_out=left[g["index"]].why) if left and g.get("index") in left else g
                for g in gpus]
        if index_space is None and any(isinstance(g, dict) and g.get("numbering")
                                       == GPU_NUMBERING_NVIDIA_SMI for g in gpus):
            index_space = "nvidia-smi"
        if index_space is None and any(isinstance(g, dict) and g.get("numbering")
                                       == GPU_NUMBERING_DRIVER for g in gpus):
            index_space = "driver"
        cfg = load_config()
        out = {"gpus": gpus,
               "probe_status": probe_status,
               "main_gpu_index": cfg.get("main_gpu_index"),
               "gpu_choice_follows": cfg.get("gpu_choice_follows"),
               "gpu_split_indices": cfg.get("gpu_split_indices"),
               "gpu_split_ratios": cfg.get("gpu_split_ratios")}
        if index_space:
            out["index_space"] = index_space
        return out
