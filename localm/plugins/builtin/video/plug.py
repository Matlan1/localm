# SPDX-License-Identifier: AGPL-3.0-or-later
"""Video plugin: ComfyUI Wan short-video generation + a library for the chat surface.

Routes (mounted by the engine, auto-scoped to the ``video`` capability):
  POST   /api/video                       - generate a clip (background job)
  GET    /api/video/history               - generated clips, newest first
  GET    /api/video/file/{name}           - serve a generated clip
  DELETE /api/video/file/{name}           - delete a clip (+ sidecar)
  POST   /api/video/file/{name}/move      - move a clip to a folder

Generation runs as a background job streamed through the kernel's /api/jobs/*
SSE endpoint. The job registry is created by ``attach_engine``, so a headless
``localm serve`` can generate too. It needs this server's own address for the
chat/media VRAM handover (see ``resolve_self_url``), and 503s with that
specific reason if it cannot be determined. The backend is selected per-plugin (default
ComfyUI Wan) and reads this plugin's own config (see backend.py). Ships DISABLED
by default.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from localm.inference.http_server import path_formatter, principal_id
from localm.audit import carry_request_privacy
from localm.media import gallery, held
from localm.media import paths as media_paths
from localm.media import request_inputs
from localm.media.native_models import (
    MAX_LORAS, LoraChoice, check_generation_extras, check_request,
)
from localm.plugins.media_config import (
    media_keep_check, media_session_is_private, range_refusal,
)
from localm.pathscrub import map_strings
from localm.jobmanager import frame_event
from localm.selfclient import resolve_self_url
from localm.settings_schema import NATIVE_FLOW_SHIFT_MAX, NATIVE_STEPS_MAX
from localm.vram import media_handover_job, restore_chat_after_media
from . import backend as _backend

_router = APIRouter()


class VideoRequest(BaseModel):
    prompt: str                       # scene description (motion verbs matter)
    negative_prompt: str | None = None
    seconds: float = 5.0
    fps: float | None = Field(None, allow_inf_nan=False)  # the model's or the workflow's own
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg: float | None = Field(None, allow_inf_nan=False)
    seed: int | None = None
    input_image: str | None = None    # path on this machine (image-to-video)
    end_image: str | None = None      # path on this machine (last frame)
    # {input: path} more input files: a loader's node id, its title or a role
    # (start_image, end_image).
    images: dict[str, str] | None = None
    # {node_id: {input_name: value}} the workflow's own fields (ComfyUI only).
    workflow_inputs: dict[str, dict[str, Any]] | None = None
    # {node_id: {input_name: value}} - see comfy_client.workflow_model_slots /
    # apply_model_overrides. Picked from the Workflow panel's model dropdowns.
    model_overrides: dict[str, dict[str, str]] | None = None
    # Native backend only: {"model"|slot: registered name or "" for automatic}
    # laid over Settings > Media > Video for this job, and registered LoRAs.
    native_models: dict[str, str] | None = None
    loras: list[LoraChoice] | None = Field(default=None, max_length=MAX_LORAS)
    # Native backend only: a sampler and scheduler by library name, and the
    # flow shift (None keeps Settings > Media > Video > Native flow shift or the model default).
    sample_method: str | None = None
    scheduler: str | None = None
    flow_shift: float | None = Field(None, ge=0.0, le=NATIVE_FLOW_SHIFT_MAX, allow_inf_nan=False)
    # Native backend only: of the steps, how many the high-noise model of a
    # two-model job runs (None: Settings > Media > Video > Native high-noise boundary decides).
    high_noise_steps: int | None = Field(None, ge=1, le=NATIVE_STEPS_MAX)


class MoveFileRequest(BaseModel):
    dest: str                         # destination directory on this machine
class RenameFileRequest(BaseModel):
    new_name: str                     # new filename (extension kept if omitted)


def _video_dir() -> Path:
    return media_paths.gallery_dir(media_paths.VIDEO_DIR_NAME)


def _video_path(name: str) -> Path:
    return media_paths.media_file("video", _video_dir(), name, "clip")


async def _require_native_size(width: int, height: int) -> None:
    """A 400 for a size the native backend refuses, before a job exists. Other
    backends keep their own checks."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )

    def _check() -> Optional[str]:
        from localm.media import backend_choice
        s = backend_choice.refine_auto(_backend.settings(load_config()), "Video")
        check_size = getattr(_backend._impl(s), "check_size", None)
        if check_size is None:
            return None
        return check_size(int(width), int(height))
    try:
        bad = await run_in_threadpool_bounded(_check, timeout=20.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading the video backend settings timed out: {e}") from e
    if bad:
        raise HTTPException(400, bad)


@_router.post("/api/video")
async def video(req: VideoRequest, request: Request):
    if not req.prompt.strip():
        raise HTTPException(400, "Empty prompt")
    refused = range_refusal(seconds=req.seconds)
    if refused:
        raise HTTPException(400, refused)
    if req.fps is not None and not (1 <= req.fps <= 60):
        raise HTTPException(400, "FPS must be between 1 and 60")
    if req.width is not None and not (16 <= req.width <= 4096):
        raise HTTPException(400, "Width must be between 16 and 4096")
    if req.height is not None and not (16 <= req.height <= 4096):
        raise HTTPException(400, "Height must be between 16 and 4096")
    if req.steps is not None and not (1 <= req.steps <= NATIVE_STEPS_MAX):
        raise HTTPException(400, f"Steps must be between 1 and {NATIVE_STEPS_MAX}")
    if req.width is not None and req.height is not None:
        await _require_native_size(req.width, req.height)
    from localm.debuglog import logger
    logger.info("video: %d-char prompt (seconds=%g)", len(req.prompt), req.seconds)
    input_image = None
    if req.input_image:
        input_image = media_paths.confined_input_image(req.input_image,
                                                       gallery.may_use(request))
    files = request_inputs.confined_files(req.images, {"end_image": req.end_image},
                                          gallery.may_use(request))
    if "start_image" in files:
        if input_image is not None:
            raise HTTPException(400, "Two files were given for start_image "
                                     "(input_image and images).")
        input_image = files.pop("start_image")
    workflow_inputs = request_inputs.check_workflow_inputs(req.workflow_inputs)
    caller_is_owner = bool(_host is not None and _host.caller_is_owner(request))
    native_choice, native_loras = check_request(req.native_models, req.loras, "video")
    native_extras = check_generation_extras(req.sample_method, req.scheduler, None)
    native_extras = {k: native_extras[k] for k in ("sample_method", "scheduler")
                     if native_extras[k]}

    # The job registry is kernel-level; the precondition here is knowing this
    # server's own address for the VRAM handover, not the GUI being attached.
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(503, "Video generation needs this server's "
                                 "background job registry, which is "
                                 "unavailable.")
    self_url = resolve_self_url(request.app)
    if not self_url:
        raise HTTPException(503, "Video generation needs this server's own "
                                 "address to free VRAM first, and it could not "
                                 "be determined.")
    # Threaded through to the VRAM handover below so it authenticates on a
    # keyless server too.
    instance_token = getattr(request.app.state, "instance_token", None)

    out_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}.mp4"
    owner = principal_id(request)
    keeps = media_keep_check(request)

    def private():
        return not keeps(peek=True) or media_session_is_private()

    @media_handover_job
    def _generate(job):
        from localm.config import load_config
        out_path = gallery.job_output_path(job, "video", out_name, keeps())
        if out_path is None:
            return False
        # Resolved here, in the job's own worker thread, not the route above.
        _cfg = load_config()
        s = _backend.prepare_for_job(_backend.settings(_cfg), _cfg)
        if s.get("warning"):
            job.push({"type": "line", "text": s["warning"]})
        if s.get("backend_note"):
            job.push({"type": "line", "text": s["backend_note"]})
        if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            from .backends import native
            s = _backend.apply_job_choice(s, native_choice, _cfg)
            refused = native.refusal(model_overrides=req.model_overrides,
                                     width=req.width, height=req.height,
                                     seconds=req.seconds, fps=req.fps,
                                     input_image=input_image, end_image=files.get("end_image"),
                                     s=s, **native_extras)
            if refused:
                job.push({"type": "line", "text": refused})
                return False
            refused = request_inputs.native_refusal(files=files,
                                                    workflow_inputs=workflow_inputs,
                                                    start_keys=native.IMAGE_KEYS)
            if refused:
                job.push({"type": "line", "text": refused})
                return False
            refused = native.lora_refusal(s, list(native_loras or []))
            if refused:
                job.push({"type": "line", "text": refused})
                return False
            if req.flow_shift is not None:
                s = dict(s)
                s["native"] = dict(s.get("native") or {}, flow_shift=req.flow_shift)
        elif req.high_noise_steps is not None:
            job.push({"type": "line", "text":
                      "High-noise steps apply to the native backend; with ComfyUI set the "
                      "workflow's own sampler steps (Add field on the Video page, "
                      "workflow_inputs in the API, --set on the command line)."})
            return False
        elif req.flow_shift is not None:
            job.push({"type": "line", "text":
                      "Flow shift applies to the native backend; with ComfyUI set the "
                      "workflow's own shift field (Add field on the Video page, "
                      "workflow_inputs in the API, --set on the command line)."})
            return False
        elif native_extras:
            job.push({"type": "line", "text":
                      "Sampler and scheduler apply to the native backend; with ComfyUI "
                      "set the workflow's own sampler fields (Add field on the Video page, "
                      "workflow_inputs in the API, --set on the command line)."})
            return False
        ok, msg = _backend.ensure_available(
            s, on_progress=lambda t: job.push({"type": "line", "text": t}))
        if not ok and _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            from localm.media import native_offer
            from .backends import native
            native_offer.push_missing(job, native_offer.job_missing("video", native, s), msg)
        from localm.media.comfy_client import push_missing_models, push_not_running
        push_not_running(job, msg)
        job.push({"type": "line", "text": msg})
        if not ok:
            return False
        from localm.vram import (decide_media_swap, media_keep_note,
                                 media_single_device_shortfall,
                                 note_other_vram_holders,
                                 release_other_native_media, unload_chat_for_media)
        placement = None
        if _backend.supports(s, "NEEDS_COMFY_SERVER"):
            from localm.media.comfy_client import resolve_media_placement
            # Per-component GPU placement (opt-in) plus the user-facing notice, in one
            # shared helper (image/music/video share this preamble). placement is
            # applied inside generate_video; notice is what to tell the user.
            placement, notice = resolve_media_placement(_cfg, s["api_url"])
            if notice:
                job.push({"type": "line", "text": notice})
        if release_other_native_media(job, s, "video").cancelled:
            return False
        swap = decide_media_swap(s)
        # The gate reads COMBINED free VRAM across a configured GPU split, but
        # each media model component loads WHOLE onto ONE card (localm ORDERS the cards
        # via --default-device, never masks - the model still lands on one), so a job that
        # "fits" in 2x4 GB combined can still OOM on one 4 GB card. When the chosen card
        # cannot hold it, swap anyway: unloading the chat model frees VRAM on every split
        # card, including that one.
        shortfall = media_single_device_shortfall(s)
        if shortfall and not swap:
            swap = True
            job.push({"type": "line", "text":
                      f"GPU {shortfall['index']} has "
                      f"{shortfall['free'] / 1024 ** 3:.1f} GB free, but this job "
                      f"needs {shortfall['needed'] / 1024 ** 3:.1f} GB on a single "
                      "card - unloading the chat model first."})
        with restore_chat_after_media(job, self_url, s, _backend, "video", instance_token,
                                      swapped=swap):
            gen_swap = False
            if swap:
                if not unload_chat_for_media(job, self_url, "video", instance_token):
                    gen_swap = True
            else:
                job.push({"type": "line", "text": media_keep_note(s)})
            note_other_vram_holders(job, s, "video")
            if _backend.supports(s, "NEEDS_COMFY_SERVER"):
                job.push({"type": "line", "text":
                          f"Submitting Wan workflow to the video backend "
                          f"({req.seconds:.0f}s clip - video is slow, be patient)..."})
            kwargs = {}
            for field in ("negative_prompt", "seconds", "fps", "width",
                          "height", "seed", "steps", "cfg"):
                value = getattr(req, field)
                if value is not None:
                    kwargs[field] = value
            if req.model_overrides:
                kwargs["model_overrides"] = req.model_overrides
            if native_loras:
                kwargs["loras"] = native_loras
            kwargs.update(native_extras)
            if req.high_noise_steps is not None:
                kwargs["high_noise_steps"] = req.high_noise_steps
            if not _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
                if files:
                    kwargs["images"] = files
                if workflow_inputs:
                    kwargs["workflow_inputs"] = workflow_inputs
                kwargs["owner"] = caller_is_owner
            elif "end_image" in files:
                kwargs["end_image"] = files["end_image"]
            if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
                kwargs["on_preview"] = lambda p: job.push(frame_event(p))
                kwargs["on_queue_state"] = lambda state: job.progress(phase=state)

            def _settle(kept, private_now, path: Path = out_path):
                nonlocal out_path
                out_path, stays = gallery.settle(job, "video", path, owner, kept,
                                              private_now)
                return stays

            ok, message = _backend.generate(
                s, req.prompt, out_path,
                self_url=self_url,
                instance_token=instance_token,
                # privacy mode: no sidecar (the clip's own metadata is stripped
                # in every mode)
                write_sidecar=not private(),
                on_progress=lambda t: job.push({"type": "line", "text": t}),
                input_image=input_image,
                swap=gen_swap,
                cancel_check=lambda: job.cancel_requested,
                placement=placement,
                cancel=lambda: job.cancel(),
                privacy=private,
                leave_nothing=lambda: not keeps(peek=True),
                settle=_settle,
                **kwargs,
            )
            push_missing_models(job, "video", message, model_overrides=req.model_overrides)
            job.push({"type": "line", "text": message})
            if ok:
                job.result = out_path.name
                if held.is_held(out_path):
                    gallery.push_held(job)
            # Recorded before the chat model reload that runs on leaving the block.
            job.mark_outcome("done" if ok else "failed")
        return ok

    job = jobs.start_fn("video", carry_request_privacy(_generate),
                        result_path=out_name,
                        owner=owner)
    return {"job_id": job.id}


@_router.get("/api/video/backend")
async def video_backend():
    """Which video backend generation will use: ``choice`` (configured),
    ``active`` (``auto`` resolved as a job resolves it, with one short probe of
    the configured ComfyUI address), ``note`` and ``warning``; for the native
    backend also ``native`` (see ``backends.native.status``). Reads config,
    the registry and the runtime directory, off the event loop."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )

    def _read():
        from localm.media import backend_choice
        s = backend_choice.refine_auto(_backend.settings(load_config()), "Video")
        out = {"choice": s.get("backend_choice"), "active": s.get("backend"),
               "note": s.get("backend_note"), "warning": s.get("warning")}
        if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            from .backends import native
            out["native"] = native.status(s)
        return out
    try:
        return await run_in_threadpool_bounded(_read, timeout=20.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading the video backend settings timed out: {e}") from e


@_router.get("/api/video/file/{name}",
             dependencies=[Depends(gallery.require_owner("video"))])
async def video_file(name: str):
    path = _video_path(name)
    media = {".mp4": "video/mp4", ".webm": "video/webm",
             ".gif": "image/gif"}.get(path.suffix.lower(),
                                      "application/octet-stream")
    return FileResponse(str(path), media_type=media, headers=gallery.file_headers(path))


@_router.delete("/api/video/file/{name}",
                dependencies=[Depends(gallery.require_owner("video"))])
async def video_delete(name: str):
    path = _video_path(name)
    sidecar = path.with_suffix(path.suffix + ".json")
    path.unlink()
    if sidecar.is_file():
        sidecar.unlink()
    gallery.forget_owner("video", name)
    return {"status": "deleted", "name": name}


@_router.post("/api/video/file/{name}/move",
              dependencies=[Depends(gallery.require_owner("video"))])
async def video_move(name: str, req: MoveFileRequest, request: Request):
    """Move a generated clip (and its sidecar) to a folder on this machine."""
    return gallery.move_out(request, "video", _video_path(name), req.dest,
                            path_formatter(request))


@_router.post("/api/video/file/{name}/rename",
              dependencies=[Depends(gallery.require_owner("video"))])
async def video_rename(name: str, req: RenameFileRequest):
    """Rename a generated clip (and its metadata sidecar) in place.

    Mirrors the image plugin's rename: rename_target re-confines the CALLER's
    string to the gallery dir, so a traversal or absolute path is rejected
    rather than escaping it - require_owner proves ownership of the source
    artifact, never authority over the destination path."""
    path = _video_path(name)
    new_name = req.new_name.strip()
    if not new_name:
        raise HTTPException(400, "Empty name")
    if not new_name.lower().endswith(path.suffix.lower()):
        new_name += path.suffix          # keep the extension
    target = media_paths.rename_target("video", path, new_name)
    path.rename(target)
    sidecar = path.with_suffix(path.suffix + ".json")
    if sidecar.is_file():
        sidecar.rename(target.with_suffix(target.suffix + ".json"))
    warning = gallery.rename_owner("video", name, target.name)
    return {"status": "renamed", "name": target.name,
            **({"warning": warning} if warning else {})}


@_router.get("/api/video/history")
async def video_history(request: Request):
    """Generated clips, newest first, with their sidecar metadata - filtered to
    the caller's own (an admin/owner sees all; unowned/legacy entries stay
    visible to everyone, matching gallery.require_owner)."""
    video_dir = _video_dir()
    show_path = path_formatter(request)
    items = []
    if video_dir.is_dir():
        files = [p for p in video_dir.iterdir()
                 if p.suffix.lower() in (".mp4", ".webm", ".gif")]
        for p in sorted(files, key=lambda f: f.stat().st_mtime,
                        reverse=True)[:100]:
            meta = gallery.read_sidecar("video", p)
            items.append({"name": p.name, "meta": map_strings(meta, show_path),
                          "path": show_path(p),
                          "size_bytes": p.stat().st_size,
                          "mtime": p.stat().st_mtime})
    allowed = set(gallery.owned_names(request, "video", [it["name"] for it in items]))
    return {"videos": [it for it in items if it["name"] in allowed],
            "held": gallery.held_items(request, "video", show_path)}


@_router.get("/api/video/comfy-models")
async def video_comfy_models(request: Request):
    """Model-file slots the active video workflow exposes (for the Workflow
    panel's model-picker dropdowns), resolved against the live ComfyUI. Reports
    unreachability explicitly rather than as an empty picker.

    Each slot also carries the localm ``model_type`` its loader node holds, the
    declared role it fills (``role_id``/``role_label`` from
    ``host.register_model_role``), and ``installed`` - decided by the SAME rule
    preflight uses to call a model missing, so the picker cannot call a slot fine
    that generation then refuses. ``roles`` reports every declared role including
    ones this workflow has no slot for, and ``registry_models`` lists this box's
    own registered component models by type. Both are answered from the registry,
    so they are returned even when ComfyUI is unreachable.

    Resolution is a blocking urlopen of ComfyUI's multi-MB /object_info (10s
    timeout), so it runs OFF the event loop.

    Bounded at a bit over comfy_object_info's own 10s urlopen timeout, which
    also covers the registry read the role join needs. settings() itself is
    also offloaded: it can reach sanitize_comfy_url's blocking DNS lookup."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.plugins.media_roles import plugin_model_roles
    # Read in the request, not in the worker: this walks the plugin manager's
    # in-memory descriptors (no I/O), and app state is not handed to a thread.
    roles = plugin_model_roles(request.app, "video")
    try:
        s = await run_in_threadpool_bounded(_backend.settings, load_config(), timeout=20.0)
        resolved = await run_in_threadpool_bounded(
            _backend._comfy_model_roles, s, roles, timeout=20.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading ComfyUI's model list timed out: {e}") from e
    out = {**resolved}
    if _host is not None and _host.caller_is_owner(request):
        out["api_url"] = s["api_url"]
    if not resolved["reachable"]:
        out["message"] = ("ComfyUI is not running or does not answer - "
                          "launch it to see available models.")
    return out


@_router.post("/api/video/comfy-launch")
async def video_comfy_launch(request: Request):
    """Start (or confirm) ComfyUI is up for the video plugin, without running a
    generation - backs the Workflow panel's "Launch ComfyUI" button. settings()
    itself is also offloaded (a separate, short budget): it can reach
    sanitize_comfy_url's blocking DNS lookup.

    Bounded at the SAME comfy_launch_timeout ensure_comfy itself will honour,
    plus a buffer."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.media.comfy_client import comfy_launch_wait_seconds
    cfg = load_config()
    budget = comfy_launch_wait_seconds(cfg) + 30.0
    try:
        s = await run_in_threadpool_bounded(_backend.settings, cfg, timeout=20.0)
        ok, message = await run_in_threadpool_bounded(
            _backend._COMFY_REF.ensure_available, s, timeout=budget)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Launching ComfyUI timed out: {e}") from e
    out = {"ok": ok, "message": path_formatter(request)(message)}
    if _host is not None and _host.caller_is_owner(request):
        out["api_url"] = s["api_url"]
    return out


_host = None


def register(host) -> None:
    global _host
    _host = host
    from localm.plugins.media_inputs import make_inputs_router
    host.mount_router(make_inputs_router("video", "video", _backend, host))
    host.mount_router(_router)
    # Workflow management (list/upload/select/delete) for the Video page, scoped
    # to this plugin's capability.
    from localm.media_workflows import make_workflow_router, migrate_legacy_override
    host.mount_router(make_workflow_router("video"))
    from localm.media.native_models import make_router as make_native_models_router
    host.mount_router(make_native_models_router("video", "video", _backend))
    from localm.media.native_workflows import make_router as make_native_workflow_router
    host.mount_router(make_native_workflow_router("video"))
    # One-time: rescue any legacy personal override left INSIDE the package
    # (localm/video_gen/wan_workflow_local.json) into home/workflows, which
    # survives a self-update (the localm/ dir is whole-tree-replaced). No-op when absent.
    migrate_legacy_override("video")

    # Register model roles
    from localm.plugins.contract import ModelRoleDescriptor
    host.register_model_role(ModelRoleDescriptor("video-unet", "Diffusion model (UNet)", "diffusion-unet"))
    host.register_model_role(ModelRoleDescriptor("video-clip", "Text encoder (CLIP)", "text-encoder", required=False))
    # The shipped Wan workflow drives a VAELoader (wan2.2_vae.safetensors), as
    # the image and music plugins do.
    host.register_model_role(ModelRoleDescriptor("video-vae", "VAE", "vae", required=False))

    # "On app start" readiness check: fire-and-forget, does not block plugin
    # registration or attempt to launch ComfyUI.
    from localm.media.comfy_client import warm_comfy_status_async
    warm_comfy_status_async()


def unregister() -> None:
    pass
