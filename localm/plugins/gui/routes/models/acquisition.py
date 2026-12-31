# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI model routes, acquisition group: pull-token redemption, the model pull,
the ComfyUI missing-model preflight and the curated ComfyUI download."""

from __future__ import annotations

import asyncio
import json
from pathlib import PurePosixPath, PureWindowsPath

from fastapi import Depends, FastAPI, HTTPException, Request

from localm import pathsafe
from localm import scopes
from localm.debuglog import logger
from localm.inference._threadpool_timeout import (ThreadCallTimeout,
                                                  run_in_threadpool_bounded)
from localm.inference.http_server import (caller_is_operator, effective_fs_access,
                                          path_formatter, principal_id,
                                          require_fs_host, require_scope)
from localm.executor import get_plugin_executor
from localm.plugins.gui.routes.models._context import ModelRouteContext
from localm.plugins.gui.web import (ComfyPlaceRequest, ComfyPullRequest,
                                    ComfySourceLookupRequest,
                                    InterruptedDismissRequest,
                                    InterruptedResumeRequest,
                                    MediaPreflightRequest, PullDiscardRequest,
                                    PullRequest, PullTokenRedeemRequest,
                                    consume_pull_grant)

# Longest filename, class_type or input_name a model-source request accepts.
_MAX_SLOT_FIELD = 255
# Seconds a model-source lookup may take before the request gives up on it:
# above comfy_resolve.MAX_HF_REQUESTS times discover._TIMEOUT. See
# test_lookup_timeout_covers_every_request_timing_out.
_LOOKUP_TIMEOUT = 150.0


def _spec_names_a_host_path(spec: str) -> bool:
    """True when *spec* TEXTUALLY names a path on the server's filesystem rather
    than a remote HuggingFace/URL spec. Makes no filesystem call.

    `localm pull` registers an existing local path IN PLACE rather than
    downloading it (model_manager/pull.py's is_local_path branch -> add_local
    with store=None), so naming one through POST /api/models/pull writes a
    caller-chosen absolute path into registry.json. That is host filesystem
    reach and belongs behind require_fs_host, not behind MODELS_WRITE alone.

    Textual and existence-INDEPENDENT. It cannot stall (a UNC spec is classified
    without the stat that would block in the SMB redirector - see
    pathsafe.is_unc_or_device_path), it cannot become an existence oracle (the
    authorisation answer is identical whether or not the file is there), and it
    has no TOCTOU. It is therefore BROADER than pull.py's own is_local_path,
    which also requires the path to exist: a non-existent absolute path is
    refused here even though pull.py would treat it as a remote spec.

    A relative spec with no ".." component is not a host path here; the pull of
    a caller without host filesystem access carries ``--remote-only`` (see
    ``_remote_only_args``), so it is never registered from this machine."""
    s = spec.strip()
    if not s:
        return False
    if pathsafe.is_unc_or_device_path(s):
        return True
    if s.startswith("~"):
        return True
    # Judge under both Windows and POSIX flavours regardless of host OS: a
    # drive-qualified spec, and the drive-relative form (a drive letter and colon
    # with no separator), are host paths.
    for flavour in (PureWindowsPath, PurePosixPath):
        pure = flavour(s)
        if pure.is_absolute() or pure.drive or pure.root:
            return True
        # A '..' component makes a relative spec a host path.
        if any(part == ".." for part in pure.parts):
            return True
    return False


def _pull_label(spec: str) -> str:
    """The Activity label of the job that runs *spec*: a path on this machine is
    registered in place, so it reads "Register <path>"; anything else is a
    download."""
    return f"Register {spec}" if _spec_names_a_host_path(spec) else f"Model pull {spec}"


def _remote_only_args(request: Request) -> list[str]:
    """``["--remote-only"]`` for a caller without host filesystem access, else
    ``[]``. Decided from the key alone, never from the spec or the disk."""
    return [] if effective_fs_access(request) == "host" else ["--remote-only"]


def _require_owner_for_legacy(request: Request) -> None:
    """A 403 unless the caller is the owner: for a file in an older format, and for one that
    the check kept out."""
    from localm.inference.http_server import caller_is_operator
    if not caller_is_operator(request):
        raise HTTPException(403, "Only the owner of this LocaLM can download or keep files that "
                                 "can run code when they are loaded.")


def register(app: FastAPI, context: ModelRouteContext) -> None:
    jobs = context.jobs

    @app.post("/api/models/pull-token/redeem",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_pull_token_redeem(req: PullTokenRedeemRequest, request: Request):
        """Redeem the single-use grant `localm gui --pull` minted for its own
        deep link (see mint_pull_grant/init.js). Only a genuine, unused,
        unexpired grant bound to this EXACT spec succeeds; anything else 403s
        and the frontend falls back to requiring an explicit human
        confirmation."""
        if not consume_pull_grant(request.app, req.spec.strip(), req.token):
            raise HTTPException(403, "Invalid or expired pull token")
        return {"ok": True}

    @app.post("/api/models/pull", dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_pull(req: PullRequest, request: Request):
        spec = req.spec.strip()
        if not spec or set(spec) <= {"-"}:
            raise HTTPException(
                400,
                "Enter a model spec: owner/repo, owner/repo:file.gguf, "
                "or an https URL.",
            )
        # A local spec is registered in place rather than downloaded, so it writes a
        # caller-chosen server path into registry.json. Gate that on host filesystem
        # reach, so a key with fs_access="none" cannot plant absolute or UNC paths.
        # The textual check runs first, so a UNC spec never reaches a stat.
        if _spec_names_a_host_path(spec):
            require_fs_host(request)
        if req.legacy_formats:
            _require_owner_for_legacy(request)
        # Fails here rather than starting a second download of the same spec
        # that cannot finish. ADVISORY ONLY, not the guard: reading the job list
        # and then starting a job are two steps, so two requests can both find
        # nothing running and both proceed. What keeps two downloads from
        # writing the same file is the cross-process lock the pull itself takes,
        # which also covers the contender this cannot see - a `localm pull` a
        # user ran in a terminal. This only spares the user a job that would
        # start and immediately refuse.
        label = _pull_label(spec)
        if any(j.get("kind") == "pull" and j.get("status") == "running"
               and j.get("label") == label for j in jobs.snapshot()):
            raise HTTPException(
                409, f"Already downloading {spec} - watch the running job "
                     f"instead of starting a second one.")
        # Pass the spec after "--" so a value like "-h" or "--help" is treated as
        # the model argument, not parsed by the CLI as an option/help flag.
        args = ["pull", *_remote_only_args(request)]
        if req.name:
            args += ["--name", req.name]
        if req.mmproj:
            args += ["--mmproj", req.mmproj]
        if req.sha256:
            args += ["--sha256", req.sha256]
        if req.store:
            if req.store not in ("copy", "move"):
                raise HTTPException(400, "store must be 'copy' or 'move'")
            args += ["--store", req.store]
        if req.model_type:
            from localm.model_manager import MODEL_TYPES
            if req.model_type not in MODEL_TYPES:
                raise HTTPException(
                    400, f"Invalid type: {req.model_type}. "
                         f"One of: {', '.join(sorted(MODEL_TYPES))}")
            args += ["--type", req.model_type]
            if req.type_is_hint:
                args += ["--type-hint"]
        if req.legacy_formats:
            args += ["--legacy-formats"]
        args += ["--", spec]
        # Stream structured download progress; suppress huggingface_hub's own
        # tqdm bars.
        job = jobs.start_cli("pull", args, extra_env={
            "LOCALM_PROGRESS_JSON": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }, host_label=_pull_label(spec), owner=principal_id(request))
        return {"job_id": job.id}

    @app.post("/api/models/pull/discard",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_pull_discard(req: PullDiscardRequest, request: Request):
        """Delete the partially downloaded data of a pull that was stopped.
        409 while a pull of the same spec is still running. Returns
        {"removed_bytes": n, "kept": "civitai" | "repo" | null}: "kept" names
        a download shape whose finished or in-progress files the discard leaves
        on disk."""
        spec = req.spec.strip()
        if not spec or set(spec) <= {"-"} or _spec_names_a_host_path(spec):
            raise HTTPException(400, "Enter a remote model spec.")
        label = _pull_label(spec)
        if any(j.get("kind") == "pull" and j.get("status") == "running"
               and j.get("label") == label for j in jobs.snapshot()):
            raise HTTPException(
                409, f"{spec} is still downloading - stop it before deleting "
                     "its partial data.")
        from localm.model_manager.pull import (
            PullInFlight, PullLockUnavailable, discard_partial_download,
            partial_download_kept,
        )

        def _discard() -> int:
            from localm.model_manager import pending_pulls
            removed = discard_partial_download(spec, req.name)
            for rec in pending_pulls.records_for_request(spec, req.name):
                if not rec["request"].get("dest_dir"):
                    pending_pulls.forget(rec["id"])
            return removed

        try:
            removed = await run_in_threadpool_bounded(_discard, timeout=60.0)
        except PullLockUnavailable as e:
            raise HTTPException(500, path_formatter(request)(e)) from e
        except PullInFlight as e:
            raise HTTPException(409, path_formatter(request)(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Deleting the partial download timed out: {e}") from e
        return {"removed_bytes": removed, "kept": partial_download_kept(spec)}

    # --------------- Interrupted downloads ---------------------------------- #

    def _pull_running(spec: str) -> bool:
        label = _pull_label(spec)
        return any(j.get("kind") == "pull" and j.get("status") == "running"
                   and j.get("label") == label for j in jobs.snapshot())

    @app.get("/api/models/pulls/interrupted",
             dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def interrupted_pulls(request: Request, include_dismissed: bool = False):
        """Downloads that stopped before finishing and are not running, and
        partial files no download claims. Returns {"downloads": [...],
        "orphans": [...]}; see pending_pulls.describe / list_orphans."""
        from localm.model_manager import pending_pulls

        def _list():
            return {"downloads": pending_pulls.list_interrupted(include_dismissed),
                    "orphans": pending_pulls.list_orphans()}

        try:
            out = await run_in_threadpool_bounded(_list, timeout=30.0)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Listing interrupted downloads timed out: {e}") from e
        running = {j.get("label") for j in jobs.snapshot()
                   if j.get("kind") == "pull" and j.get("status") == "running"}
        out["downloads"] = [d for d in out["downloads"]
                            if _pull_label(d['spec']) not in running]
        show = path_formatter(request)
        for d in out["downloads"]:
            d["held"] = [show(line) for line in d["held"]]
        return out

    @app.post("/api/models/pulls/interrupted/{pull_id}/resume",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def interrupted_pull_resume(pull_id: str, req: InterruptedResumeRequest,
                                      request: Request):
        """Start the recorded pull again with its options as a job. Unless
        *fresh*, the source is checked first: {"status": "changed", "detail", "compared"}
        when it changed (nothing is started), else {"status": "started",
        "job_id", "spec", "note"}. *fresh* deletes the partial data first."""
        from localm.model_manager import pending_pulls
        from localm.model_manager.pull import PullInFlight, PullLockUnavailable
        from localm.netpolicy import (NetworkPolicyError, downloads_allowed_when_off,
                                      network_mode)
        try:
            rec = await run_in_threadpool_bounded(
                pending_pulls.get_interrupted, pull_id, timeout=20.0)
        except pending_pulls.UnknownPull as e:
            raise HTTPException(404, "No such interrupted download.") from e
        except PullInFlight as e:
            raise HTTPException(409, str(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Reading the download record timed out: {e}") from e
        if not pending_pulls.resumable(rec):
            raise HTTPException(400, "This download cannot be resumed; delete or dismiss it.")
        spec = str(rec["request"]["spec"])
        if rec["request"].get("dest_dir") or _spec_names_a_host_path(spec):
            require_fs_host(request)
        if rec["request"].get("legacy_formats") or req.keep_anyway:
            _require_owner_for_legacy(request)
        if network_mode() == "off" and not downloads_allowed_when_off():
            from localm.config import net_off_download_refusal
            raise HTTPException(
                403, net_off_download_refusal("the download was not resumed"))
        if _pull_running(spec):
            raise HTTPException(409, f"Already downloading {spec}.")
        note = ""
        if req.fresh:
            try:
                await run_in_threadpool_bounded(
                    pending_pulls.delete_interrupted, pull_id, timeout=60.0)
            except PullLockUnavailable as e:
                raise HTTPException(500, path_formatter(request)(e)) from e
            except (PullInFlight, pending_pulls.DownloadComplete) as e:
                raise HTTPException(409, path_formatter(request)(e)) from e
            except pending_pulls.UnknownPull:
                pass
            except ThreadCallTimeout as e:
                raise HTTPException(504, f"Deleting the partial download timed out: {e}") from e
            except OSError as e:
                raise HTTPException(500, path_formatter(request)(e)) from e
        else:
            try:
                check = await run_in_threadpool_bounded(
                    pending_pulls.check_upstream, rec, timeout=120.0)
            except NetworkPolicyError as e:
                raise HTTPException(403, f"Network policy refused the check: {e}") from e
            except ThreadCallTimeout as e:
                raise HTTPException(504, f"Checking the download source timed out: {e}") from e
            if check.get("refused"):
                raise HTTPException(403, f"Network policy refused the check: {check['detail']}")
            if check["changed"]:
                return {"status": "changed", "detail": check["detail"], "spec": spec,
                        "compared": check["compared"]}
            note = check["detail"]
        keep = ["--keep-anyway"] if req.keep_anyway else []
        job = jobs.start_cli("pull", ["pull", *_remote_only_args(request), *keep,
                                      *pending_pulls.resume_args(rec)], extra_env={
            "LOCALM_PROGRESS_JSON": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }, host_label=_pull_label(spec), owner=principal_id(request))
        return {"status": "started", "job_id": job.id, "spec": spec, "note": note}

    @app.post("/api/models/pulls/interrupted/{pull_id}/delete",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def interrupted_pull_delete(pull_id: str, request: Request):
        """Delete the partial data of an interrupted download and its record.
        Returns {"removed_bytes": n}; 409 while a download of it runs; 500
        when a file could not be deleted (the record is kept). A download into
        a ComfyUI folder needs host filesystem access."""
        from localm.model_manager import pending_pulls
        from localm.model_manager.pull import PullInFlight, PullLockUnavailable
        try:
            rec = await run_in_threadpool_bounded(
                pending_pulls.get_interrupted, pull_id, timeout=20.0)
        except pending_pulls.UnknownPull as e:
            raise HTTPException(404, "No such interrupted download.") from e
        except PullInFlight as e:
            raise HTTPException(409, str(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Reading the download record timed out: {e}") from e
        if rec["request"].get("dest_dir"):
            require_fs_host(request)
        try:
            removed = await run_in_threadpool_bounded(
                pending_pulls.delete_interrupted, pull_id, timeout=60.0)
        except pending_pulls.UnknownPull as e:
            raise HTTPException(404, "No such interrupted download.") from e
        except PullLockUnavailable as e:
            raise HTTPException(500, path_formatter(request)(e)) from e
        except (PullInFlight, pending_pulls.DownloadComplete) as e:
            raise HTTPException(409, path_formatter(request)(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Deleting the partial download timed out: {e}") from e
        except OSError as e:
            raise HTTPException(500, path_formatter(request)(e)) from e
        return {"removed_bytes": removed}

    @app.post("/api/models/pulls/interrupted/{pull_id}/dismiss",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def interrupted_pull_dismiss(pull_id: str, req: InterruptedDismissRequest):
        """Hide (dismissed true) or show again an interrupted download; its
        files and record stay. Returns the download's view."""
        from localm.model_manager import pending_pulls
        from localm.model_manager.pull import PullInFlight
        try:
            return await run_in_threadpool_bounded(
                pending_pulls.set_dismissed, pull_id, req.dismissed, timeout=20.0)
        except pending_pulls.UnknownPull as e:
            raise HTTPException(404, "No such interrupted download.") from e
        except PullInFlight as e:
            raise HTTPException(409, str(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Updating the download record timed out: {e}") from e

    @app.post("/api/models/pulls/orphans/{orphan_id}/delete",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def orphan_partial_delete(orphan_id: str, request: Request):
        """Delete a partial file no download claims. Returns {"removed_bytes"}."""
        from localm.model_manager import pending_pulls
        from localm.model_manager.pull import PullInFlight, PullLockUnavailable
        try:
            removed = await run_in_threadpool_bounded(
                pending_pulls.delete_orphan, orphan_id, timeout=60.0)
        except pending_pulls.UnknownPull as e:
            raise HTTPException(404, "No such partial file.") from e
        except PullLockUnavailable as e:
            raise HTTPException(500, path_formatter(request)(e)) from e
        except PullInFlight as e:
            raise HTTPException(409, path_formatter(request)(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Deleting the partial file timed out: {e}") from e
        except OSError as e:
            raise HTTPException(500, path_formatter(request)(e)) from e
        return {"removed_bytes": removed}

    # --------------- ComfyUI missing-model pre-check + curated pull -------- #
    # Read-only pre-check the frontend calls before submitting a generate job: does
    # the currently-configured workflow reference any model file ComfyUI does not
    # have, and if so, is there a curated HuggingFace source to download it from.

    def _discard_note(_text: str) -> None:
        """Drops the workflow builder's notes: a read-only pre-check reports
        missing models only."""

    def _build_check_workflow(kind: str, overrides: MediaPreflightRequest):
        """Load *kind*'s currently-configured workflow template and shape it
        with the same model-relevant overrides the generate form has pending,
        mirroring the load-template -> apply_model_overrides -> _build_*_workflow
        steps generate_image / generate_video / generate_music do - minus
        actually submitting a job. ``model_overrides`` (the per-slot picks from
        the Workflow panel's model dropdowns) is applied FIRST, exactly like the
        real generate call, so a picked-but-not-installed model is caught here
        too - otherwise this check would silently validate the template's
        default filenames instead of what will actually run. input_image is
        always None: the image/video builders upload it to ComfyUI as a real
        network call, which a read-only check must never do. Returns the shaped
        workflow dict, or raises ValueError for an unknown *kind*."""
        if kind == "image":
            from localm.image_gen.comfy import _build_image_workflow
            from localm.image_gen.comfy import apply_model_overrides, workflow_path
            workflow = json.loads(workflow_path().read_text(encoding="utf-8"))
            if overrides.model_overrides:
                apply_model_overrides(workflow, overrides.model_overrides)
            _build_image_workflow(
                workflow, prompt="", api_url="", guidance=None, negative_prompt=None,
                cfg=None, seed=0, clip_name1=overrides.clip_name1,
                clip_name2=overrides.clip_name2, lora_name=overrides.lora_name,
                lora_strength_model=1.0, lora_strength_clip=0.5, input_image=None,
                denoise=None, fast_dequant=True, say=_discard_note, check_only=True)
            return workflow
        if kind == "video":
            from localm.video_gen.comfy import _build_video_workflow
            from localm.video_gen.comfy import apply_model_overrides, workflow_path
            workflow = json.loads(workflow_path().read_text(encoding="utf-8"))
            if overrides.model_overrides:
                apply_model_overrides(workflow, overrides.model_overrides)
            _build_video_workflow(
                workflow, prompt="", negative_prompt=None, frames=1, fps=8,
                width=None, height=None, steps=1, cfg=None, seed=0,
                float_type=None, check_only=True)
            return workflow
        if kind == "music":
            from localm.music_gen.comfy import _build_music_workflow
            from localm.music_gen.comfy import apply_model_overrides, workflow_path
            workflow = json.loads(workflow_path().read_text(encoding="utf-8"))
            if overrides.model_overrides:
                apply_model_overrides(workflow, overrides.model_overrides)
            _build_music_workflow(
                workflow, tags="", lyrics_text="", duration_seconds=1.0, seed=0,
                steps=1, cfg=1.0, lyrics_strength=1.0,
                ckpt_name=overrides.ckpt_name, float_type=None, check_only=True)
            return workflow
        raise ValueError(f"Unknown media kind: {kind}")

    def _source_json(download) -> dict:
        """The client-facing view of a comfy_resolve.ComfyDownload."""
        return {"repo": download.repo, "file": download.path,
                "size_bytes": download.size_bytes, "model_type": download.model_type,
                "sha256": download.sha256, "origin": download.origin}

    def _download_dest(download, plugin):
        """The ComfyUI folder *download* goes into for *plugin*
        (``models/<comfy_subfolder>/<subdir>``), or None when no ComfyUI folder
        is configured (managed_comfy.comfy_models_dest_dir)."""
        from localm.media.managed_comfy import comfy_models_dest_dir
        base = comfy_models_dest_dir(download.comfy_subfolder, plugin=plugin)
        if base is None or not download.subdir:
            return base
        return base.joinpath(*download.subdir.split("/"))

    def _pull_place(download, plugin):
        """``(destination, extra pull arguments)`` of *download*: the destination as
        ``_download_dest``. A file that goes into ``comfyui-models`` is put on the model
        list, under the name it has there or a free one; one that goes into the person's
        own ComfyUI is not."""
        from localm.config import home_dir, load_registry
        from localm.model_manager.registry import _unique_registry_name, find_aliases_by_path
        from localm.models_folder import COMFY_MODELS
        dest = _download_dest(download, plugin)
        if dest is None or home_dir() / COMFY_MODELS not in dest.parents:
            return dest, ["--no-register"]
        file, reg = dest / PurePosixPath(download.path).name, load_registry()
        name = next(iter(find_aliases_by_path(file, reg)), None) or _unique_registry_name(reg, file.stem)
        return dest, ["--type-hint", "--name", name, *(["--comfy-plugin", plugin] if plugin else [])]

    def _comfy_place(req, plugin):
        """The file name, its size and what is asked about it (``comfy_own.place_question``),
        for ``model_comfy_place``; None when nothing is asked or its source is not known."""
        from localm.media import comfy_own
        from localm.model_manager import sources
        from localm.model_manager.comfy_resolve import lookup_comfy_download
        from localm.netpolicy import NetworkPolicyError
        if req.spec:
            version, _, file_id = req.spec.strip().removeprefix("civitai:").partition(":")
            try:
                found = sources.CivitAISource().resolve_download(
                    version, file_id or None, include_legacy_formats=req.legacy_formats)
            except (sources.ModelSourceError, NetworkPolicyError) as e:
                logger.debug("nothing is asked about %s, its download says why: %s", req.spec, e)
                return None
            plugin, folder, name = comfy_own.CIVITAI_PLUGIN, found.comfy_subfolder or "", found.filename
        else:
            found = lookup_comfy_download(req.filename, req.class_type, req.input_name).download
            if found is None:
                return None
            folder = "/".join(filter(None, (found.comfy_subfolder, found.subdir)))
            name = PurePosixPath(found.path).name
        question = comfy_own.place_question(folder, name, found.size_bytes, plugin)
        return question and (name, found.size_bytes, question)

    @app.post("/api/media/{kind}/preflight",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def media_preflight(kind: str, req: MediaPreflightRequest, request: Request):
        """Read-only pre-check for missing ComfyUI models. Returns
        {"status": "verified"|"unavailable", "missing": [...], "warning": str}.
        "unavailable" means the check itself could not run (the workflow
        template failed to build); "missing" is [] in that case too, so a
        caller must read status rather than infer success from an empty
        list. "verified" means the check ran to completion, whether or not
        it found anything missing. ``dest_dir`` of an entry is null for a key that
        is not the owner's."""
        is_owner = caller_is_operator(request)
        if kind not in ("image", "video", "music"):
            raise HTTPException(404, f"Unknown media kind: {kind}")
        if kind == "image" and req.lora_name:
            # The same lexical guard plug.py's _validate_lora_name applies to the real
            # generate route, so a path-traversal or UNC shaped value is rejected here
            # too instead of producing a check-workflow missing its LoraLoader node.
            from localm.image_gen.comfy import is_safe_lora_name
            stripped = req.lora_name.strip()
            if not is_safe_lora_name(stripped):
                raise HTTPException(400, "Invalid LoRA name")
            req.lora_name = stripped
        from localm.media.native_models import apply_choice, validate_choice
        try:
            native_choice = validate_choice(req.native_models, kind)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        from localm.media import native_offer
        from localm.media.comfy_client import describe_missing_models
        from localm.model_manager.comfy_resolve import (
            cached_comfy_download, curated_comfy_download, search_refusal,
        )
        from localm.plugins.lookup import PluginUnavailable, plugin_api

        def _native_check():
            """The preflight answer when the image or video plugin runs the
            native backend, or None when it runs ComfyUI. With no model set,
            ``missing`` lists every recommended file not yet downloaded."""
            from localm.config import load_config
            from localm.media import backend_choice
            plugin_backend = plugin_api(kind, "backend")
            s = backend_choice.refine_auto(plugin_backend.settings(load_config()),
                                           kind.capitalize())
            if s.get("backend") != "native":
                return None
            native = plugin_api(kind, "backends.native")
            s = apply_choice(s, native_choice)
            return native_offer.from_status(s, native.status(s))

        def _native_music_check():
            """The preflight answer when the music plugin runs the native
            backend (each default model not downloaded yet, offered for
            download), or None when it runs ComfyUI."""
            from localm.config import load_config
            from localm.media import backend_choice
            s = backend_choice.refine_auto(
                plugin_api("music", "backend").settings(load_config()), "Music")
            if s.get("backend") != "native":
                return None
            native = plugin_api("music", "backends.native")
            s = apply_choice(s, native_choice)
            return native_offer.from_music_status(s, native.status(s))

        def _workflow_check(wid: str):
            """The models of native workflow *wid* that are not registered,
            with their downloads (``native_workflows.resolve``)."""
            from localm.media import native_workflows
            try:
                wf = native_workflows.get_workflow(kind, wid)
            except native_workflows.WorkflowNotFound:
                return {"status": "unavailable", "missing": [],
                        "warning": f"No such {kind} workflow: {wid}."}
            res = native_workflows.resolve(wf, kind)
            return {"status": "verified", "missing": res["missing"],
                    "warning": " ".join(res["notes"]) or None}

        def _check():
            if req.native_workflow:
                try:
                    return _workflow_check(req.native_workflow)
                except Exception as e:
                    logger.warning("%s workflow preflight failed: %s", kind, e)
                    return {"status": "unavailable", "missing": [],
                            "warning": f"Could not check the workflow's {kind} models: {e}"}
            if kind in ("image", "video", "music"):
                try:
                    native_answer = (_native_music_check() if kind == "music"
                                     else _native_check())
                except PluginUnavailable as e:
                    return {"status": "unavailable", "missing": [], "warning": str(e)}
                except Exception as e:
                    logger.warning("%s backend preflight failed: %s", kind, e)
                    return {"status": "unavailable", "missing": [],
                            "warning": f"Could not check {kind} models before generating."}
                if native_answer is not None:
                    return native_answer
            try:
                workflow = _build_check_workflow(kind, req)
            except Exception as e:
                logger.debug("preflight workflow build failed for %s: %s", kind, e)
                return {
                    "status": "unavailable",
                    "missing": [],
                    "warning": f"Could not check {kind} models before generating.",
                }
            # The address this plugin's generation uses.
            from localm.config import load_config
            api_url = plugin_api(kind, "backend").settings(load_config())["api_url"]
            missing = describe_missing_models(workflow, api_url)

            results = []
            for slot in missing:
                download = (curated_comfy_download(slot.filename)
                            or cached_comfy_download(slot.filename, slot.class_type,
                                                     slot.input_name))
                entry = {
                    "class_type": slot.class_type,
                    "input_name": slot.input_name,
                    "filename": slot.filename,
                    "source": None,
                    "dest_dir": None,
                    "searchable": False,
                    "reason": "",
                    "detail": "",
                }
                if download is not None:
                    # Stays inside this offloaded call. See
                    # tests/test_comfy_media_routes_offloaded.py.
                    dest_dir = _download_dest(download, kind)
                    entry["source"] = _source_json(download)
                    entry["dest_dir"] = str(dest_dir) if dest_dir is not None and is_owner else None
                else:
                    refusal = search_refusal(slot.filename, slot.class_type,
                                             slot.input_name)
                    entry["searchable"] = refusal is None
                    if refusal is not None:
                        entry["reason"] = refusal.reason
                        entry["detail"] = refusal.detail
                results.append(entry)
            return {"status": "verified", "missing": results, "warning": ""}

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(get_plugin_executor(), _check)

    @app.post("/api/models/comfy-source/lookup",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_comfy_source_lookup(req: ComfySourceLookupRequest, request: Request):
        """Find where to download one missing ComfyUI workflow model file: the
        curated table, else a HuggingFace search by exact file name
        (comfy_resolve.lookup_comfy_download), which makes network requests.

        Returns {"status", "source", "dest_dir", "reason", "detail"}. status is
        one of comfy_resolve's LOOKUP_* values; source and dest_dir are set only
        when it is "found", and reason only when it is "unsupported"; dest_dir is
        null for a key that is not the owner's."""
        is_owner = caller_is_operator(request)
        from localm.model_manager.comfy_resolve import lookup_comfy_download
        from localm.plugins.media_config import MEDIA_PLUGINS
        for value in (req.filename, req.class_type, req.input_name):
            if len(value) > _MAX_SLOT_FIELD:
                raise HTTPException(400, "Field too long")
        plugin = req.plugin if req.plugin in MEDIA_PLUGINS else None

        def _lookup():
            lookup = lookup_comfy_download(req.filename, req.class_type, req.input_name)
            out = {"status": lookup.status, "source": None, "dest_dir": None,
                   "reason": lookup.reason, "detail": lookup.detail}
            if lookup.download is not None:
                out["source"] = _source_json(lookup.download)
                dest = _download_dest(lookup.download, plugin)
                out["dest_dir"] = str(dest) if dest is not None and is_owner else None
            return out

        try:
            return await run_in_threadpool_bounded(_lookup, timeout=_LOOKUP_TIMEOUT)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Looking up the model source timed out: {e}") from e

    @app.post("/api/models/comfy-place",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_comfy_place(req: ComfyPlaceRequest, request: Request):
        """What the page asks before a download for the person's own ComfyUI that this
        ComfyUI would not find: a CivitAI file (*spec*) or a missing workflow file.

        Returns {"ask": false}, or {"ask": true, "exists", "ways", "filename",
        "size_bytes", "localm_dir", "comfyui_dir"}: *exists* when LocaLM's folder holds
        the file already, *ways* the values of comfy_downloads to choose from ("localm":
        download it there all the same), *size_bytes* null when it is not known. A key
        that is not the owner's may not change the setting: it gets no other way than
        "localm", is not asked when that is none, and gets null for both folders."""
        from localm.plugins.media_config import MEDIA_PLUGINS
        if any(len(v) > _MAX_SLOT_FIELD
               for v in (req.spec, req.filename, req.class_type, req.input_name)):
            raise HTTPException(400, "Field too long")
        try:
            asked = await run_in_threadpool_bounded(
                _comfy_place, req, req.plugin if req.plugin in MEDIA_PLUGINS else None,
                timeout=_LOOKUP_TIMEOUT)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Checking your ComfyUI timed out: {e}") from e
        if asked is None:
            return {"ask": False}
        name, size, question = asked
        is_owner = caller_is_operator(request)
        ways = [way for way in question.ways if is_owner or way == "localm"]
        if not ways:
            return {"ask": False}
        return {"ask": True, "exists": question.exists, "filename": name, "size_bytes": size, "ways": ways,
                "localm_dir": str(question.ours) if is_owner else None,
                "comfyui_dir": str(question.theirs) if is_owner else None}

    @app.post("/api/models/pull-comfy-source",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def model_pull_comfy_source(req: ComfyPullRequest, request: Request):
        """Download one ComfyUI workflow model file into the folder for the ComfyUI
        in use (``_pull_place``). The source comes from the curated table, else, when
        class_type and input_name are given, from
        comfy_resolve.lookup_comfy_download for that slot; the client never
        names a repository or path. 400 when neither has a source. When the
        client sends the repo and file it showed the user, 409 when the source
        resolved now differs from them, and nothing is downloaded.

        Requires host filesystem access, the same gate /api/models/scan uses on
        the same folder: the destination can be `<comfy_workdir>/models/<subfolder>`,
        and comfy_workdir may be a UNC path."""
        from localm.model_manager.comfy_resolve import (
            curated_comfy_download, lookup_comfy_download,
        )
        from localm.plugins.media_config import MEDIA_PLUGINS
        require_fs_host(request)
        filename = req.filename.strip()
        source = curated_comfy_download(filename)
        if source is None and req.class_type and req.input_name:
            if max(len(filename), len(req.class_type),
                   len(req.input_name)) > _MAX_SLOT_FIELD:
                raise HTTPException(400, "Field too long")
            try:
                lookup = await run_in_threadpool_bounded(
                    lookup_comfy_download, filename, req.class_type, req.input_name,
                    timeout=_LOOKUP_TIMEOUT)
            except ThreadCallTimeout as e:
                raise HTTPException(504, f"Looking up the model source timed out: {e}") from e
            source = lookup.download
        if source is None:
            raise HTTPException(400, f"No download source for: {req.filename}")
        if ((req.repo is not None and req.repo != source.repo)
                or (req.file is not None and req.file != source.path)):
            raise HTTPException(
                409, f"The download source for {req.filename} changed since it was "
                     f"shown; it is now {source.repo} / {source.path}. Search again.")
        # req.plugin is a selector into the server's own per-plugin config, not a
        # path; an unrecognized value falls back to no plugin context (the global
        # comfy_workdir).
        plugin = req.plugin if req.plugin in MEDIA_PLUGINS else None
        try:
            dest_dir, extra = await run_in_threadpool_bounded(
                _pull_place, source, plugin, timeout=20.0)
        except ThreadCallTimeout as e:
            raise HTTPException(
                504, f"Resolving the ComfyUI download destination timed out: {e}") from e
        if dest_dir is None:
            raise HTTPException(
                400,
                "No ComfyUI folder is configured to download into - set the "
                "'ComfyUI folder' field in Settings > Media (per-plugin or "
                "shared), or enable the managed ComfyUI instance.")
        args = ["pull", "--type", source.model_type, "--comfy-dest-dir", str(dest_dir), *extra]
        if source.sha256:
            args += ["--sha256", source.sha256]
        args += ["--", source.spec]
        job = jobs.start_cli("pull", args, extra_env={
            "LOCALM_PROGRESS_JSON": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }, host_label=_pull_label(source.spec), owner=principal_id(request))
        return {"job_id": job.id}
