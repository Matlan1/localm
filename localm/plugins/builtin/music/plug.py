# SPDX-License-Identifier: AGPL-3.0-or-later
"""Music plugin: ACE-Step music generation (native or ComfyUI) + a library for the chat surface.

Routes (mounted by the engine, auto-scoped to the ``music`` capability):
  POST   /api/music                       - generate a track (background job)
  GET    /api/music/backend               - which backend generates, and what it uses
  GET    /api/music/history               - generated tracks, newest first
  GET    /api/music/file/{name}           - serve a generated track
  DELETE /api/music/file/{name}           - delete a track (+ sidecar)
  POST   /api/music/file/{name}/move      - move a track to a folder

Generation runs as a background job streamed through the kernel's /api/jobs/*
SSE endpoint. The GUI is not required: the job registry is created by
``attach_engine``, so a headless ``localm serve`` can generate too.
It still needs this server's own address for the chat/media VRAM handover (see
``resolve_self_url``), and 503s with that specific reason if it cannot be
determined. The backend is selected per-plugin (``auto``: ComfyUI when one is
set up, else the native ACE-Step runtime) and reads this plugin's own config
(see backend.py). Ships DISABLED by default.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from localm.inference.http_server import path_formatter, principal_id
from localm.audit import carry_request_privacy
from localm.media import gallery, held
from localm.media.acestep_v1 import constants as v1_constants
from localm.media import paths as media_paths
from localm.media import request_inputs
from localm.media.native_models import check_request
from localm.plugins.media_config import (
    media_keep_check, media_session_is_private, range_refusal,
)
from localm.pathscrub import map_strings
from localm.selfclient import resolve_self_url
from localm.settings_schema import NATIVE_STEPS_MAX
from localm.vram import media_handover_job, restore_chat_after_media
from . import backend as _backend

_router = APIRouter()


class AceStepV1Options(BaseModel):
    """ACE-Step v1 sampling inputs beyond the shared ones (steps, cfg, shift, sampler,
    lyrics strength). Native backend with an ACE-Step v1 checkpoint only."""
    guidance_type: Literal["apg", "cfg", "cfg_star"] | None = None
    omega: float | None = Field(None, allow_inf_nan=False)
    guidance_interval: float | None = Field(None, allow_inf_nan=False)
    guidance_decay: float | None = Field(None, allow_inf_nan=False)
    min_guidance: float | None = Field(None, allow_inf_nan=False)
    text_guidance: float | None = Field(None, allow_inf_nan=False)
    lyric_guidance: float | None = Field(None, allow_inf_nan=False)
    erg_tag: bool | None = None
    erg_lyric: bool | None = None
    erg_diffusion: bool | None = None
    oss_steps: list[int] | str | None = None


class MusicRequest(BaseModel):
    tags: str                         # style prompt: genre, mood, instruments
    lyrics: str | None = None         # None/empty = instrumental
    duration_seconds: float = 120.0   # arbitrary track length
    seed: int | None = None
    steps: int | None = None
    cfg: float | None = Field(None, allow_inf_nan=False)
    lyrics_strength: float | None = Field(None, allow_inf_nan=False)
    sampler_name: str | None = None   # KSampler override, e.g. "euler_ancestral"
    scheduler: str | None = None      # KSampler override, e.g. "karras"
    shift: float | None = Field(None, allow_inf_nan=False)        # ModelSamplingSD3 override
    # {node_id: {input_name: value}} - see comfy_client.workflow_model_slots /
    # apply_model_overrides. Picked from the Workflow panel's model dropdowns.
    model_overrides: dict[str, dict[str, str]] | None = None
    # Native backend only: {component: registered name or "" for the default}
    # laid over Settings > Media > Music for this job (components: dit, text_encoder,
    # vae, lm, vocoder), and "variant" ("turbo" or "base") for an ACE-Step 1.5
    # .safetensors DiT without its config.json.
    native_models: dict[str, str] | None = None
    # Native backend with an ACE-Step v1 checkpoint only; see AceStepV1Options.
    acestep_v1: AceStepV1Options | None = None
    # ACE-Step 1.5 encoder values: tempo, key ("C major"), beats per bar, vocal
    # language code. A value the workflow has no input for is reported.
    bpm: int | None = Field(None, ge=10, le=300)
    keyscale: str | None = Field(None, max_length=16)
    timesignature: Literal["2", "3", "4", "6"] | None = None
    language: str | None = Field(None, max_length=16)
    # Path on this machine of a reference audio for the workflow's audio loader.
    reference_audio: str | None = None
    # {input: path} files for the workflow's own loaders (node id or title).
    images: dict[str, str] | None = None
    # {node_id: {input_name: value}} the workflow's own fields (ComfyUI only).
    workflow_inputs: dict[str, dict[str, Any]] | None = None


class MoveFileRequest(BaseModel):
    dest: str                         # destination directory on this machine
class RenameFileRequest(BaseModel):
    new_name: str                     # new filename (extension kept if omitted)


_AUDIO_TYPES = {".mp3": "audio/mpeg", ".flac": "audio/flac", ".wav": "audio/wav",
                ".ogg": "audio/ogg"}


def _music_dir() -> Path:
    return media_paths.gallery_dir(media_paths.MUSIC_DIR_NAME)


def _music_path(name: str) -> Path:
    return media_paths.media_file("music", _music_dir(), name, "track")


def _request_refusal(s: dict, req: MusicRequest, choice: dict) -> str | None:
    """Why the backend of settings *s* cannot honour *req* (with the job's native model
    *choice* already laid over *s* when the backend is the built-in one), or None."""
    if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
        from .backends import native
        return native.refusal(
            model_overrides=req.model_overrides, sampler_name=req.sampler_name,
            scheduler=req.scheduler, lyrics_strength=req.lyrics_strength, s=s,
            acestep_v1=req.acestep_v1, steps=req.steps, cfg=req.cfg, shift=req.shift,
            duration_seconds=req.duration_seconds, lyrics=req.lyrics)
    refused = _backend.native_choice_refusal(s, choice)
    if refused:
        return refused
    refusal = getattr(_backend._impl(s), "refusal", None)
    if refusal is None:
        return None
    return refusal(model_overrides=req.model_overrides, sampler_name=req.sampler_name,
                   scheduler=req.scheduler, lyrics_strength=req.lyrics_strength,
                   acestep_v1=req.acestep_v1)


async def _require_native_acceptance(req: MusicRequest) -> None:
    """A 400 for settings the native backend refuses, before a job exists.
    Other backends keep their own checks."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )

    def _check() -> str | None:
        from localm.media import backend_choice
        s = backend_choice.refine_auto(_backend.settings(load_config()), "Music")
        from localm.media.native_models import check_request as check_native
        from localm.media.native_models import apply_choice
        choice, _ = check_native(req.native_models, None, "music")
        if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            s = apply_choice(s, choice) if choice else s
        return _request_refusal(s, req, choice)
    try:
        bad = await run_in_threadpool_bounded(_check, timeout=20.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading the music backend settings timed out: {e}") from e
    if bad:
        raise HTTPException(400, bad)


@_router.post("/api/music")
async def music(req: MusicRequest, request: Request):
    if not req.tags.strip():
        raise HTTPException(400, "Empty style tags")
    refused = range_refusal(duration_seconds=req.duration_seconds)
    if refused:
        raise HTTPException(400, refused)
    if req.steps is not None and not (1 <= req.steps <= NATIVE_STEPS_MAX):
        raise HTTPException(400, f"Steps must be between 1 and {NATIVE_STEPS_MAX}")
    if (req.sampler_name is not None or req.scheduler is not None
            or req.lyrics_strength is not None or req.model_overrides
            or req.acestep_v1 is not None or req.cfg is not None or req.shift is not None
            or req.native_models or req.lyrics
            or not v1_constants.MIN_DURATION_S <= req.duration_seconds <= v1_constants.MAX_DURATION_S):
        await _require_native_acceptance(req)
    from localm.debuglog import logger
    logger.info("music: %d-char tags (duration=%gs)",
                len(req.tags), req.duration_seconds)

    # The job registry is kernel-level, so the real precondition is knowing this
    # server's own address for the VRAM handover, not the GUI being attached.
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(503, "Music generation needs this server's "
                                 "background job registry, which is "
                                 "unavailable.")
    self_url = resolve_self_url(request.app)
    if not self_url:
        raise HTTPException(503, "Music generation needs this server's own "
                                 "address to free VRAM first, and it could not "
                                 "be determined.")
    # Threaded through to the VRAM handover below so it authenticates on a
    # keyless server too - see selfclient.self_request's docstring.
    instance_token = getattr(request.app.state, "instance_token", None)

    files = request_inputs.confined_files(req.images, {"reference_audio": req.reference_audio},
                                          gallery.may_use(request))
    workflow_inputs = request_inputs.check_workflow_inputs(req.workflow_inputs)
    caller_is_owner = bool(_host is not None and _host.caller_is_owner(request))
    encoder_values = {k: getattr(req, k) for k in ("bpm", "keyscale", "timesignature",
                                                   "language")
                      if getattr(req, k) is not None}
    native_choice, _ = check_request(req.native_models, None, "music")
    out_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}.flac"
    owner = principal_id(request)
    keeps = media_keep_check(request)

    def private():
        return not keeps(peek=True) or media_session_is_private()

    @media_handover_job
    def _generate(job):
        from localm.config import load_config
        out_path = gallery.job_output_path(job, "music", out_name, keeps())
        if out_path is None:
            return False
        # Resolved here, in the job's own worker thread, not the route above.
        # See test_comfy_media_routes_offloaded.
        _cfg = load_config()
        s = _backend.prepare_for_job(_backend.settings(_cfg), _cfg)
        if s.get("warning"):
            job.push({"type": "line", "text": s["warning"]})
        if s.get("backend_note"):
            job.push({"type": "line", "text": s["backend_note"]})
        track_path = out_path.with_suffix(
            getattr(_backend._impl(s), "OUTPUT_SUFFIX", out_path.suffix))
        if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            s = _backend.apply_job_choice(s, native_choice, _cfg)
        refused = _request_refusal(s, req, native_choice)
        if refused:
            job.push({"type": "line", "text": refused})
            return False
        if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            refused = request_inputs.native_refusal(files=files,
                                                    workflow_inputs=workflow_inputs,
                                                    start_keys=())
            if not refused and encoder_values:
                refused = ("Tempo, key, time signature and language apply to a ComfyUI "
                           "ACE-Step 1.5 workflow; the built-in backend does not take them yet.")
            if refused:
                job.push({"type": "line", "text": refused})
                return False
        ok, msg = _backend.ensure_available(
            s, on_progress=lambda t: job.push({"type": "line", "text": t}))
        if not ok and _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            from localm.media import native_offer
            from .backends import native
            native_offer.push_missing(job, native_offer.job_missing("music", native, s), msg)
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
            # applied inside generate_music; notice is what to tell the user.
            placement, notice = resolve_media_placement(_cfg, s["api_url"])
            if notice:
                job.push({"type": "line", "text": notice})
        elif _cfg.get("comfy_gpu_placement"):
            job.push({"type": "line", "text":
                      "Per-component GPU placement applies to ComfyUI only; the native "
                      "backend loads each model on one GPU."})
        if release_other_native_media(job, s, "music").cancelled:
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
        with restore_chat_after_media(job, self_url, s, _backend, "music", instance_token,
                                      swapped=swap):
            gen_swap = False
            if swap:
                if not unload_chat_for_media(job, self_url, "music", instance_token):
                    gen_swap = True
            else:
                job.push({"type": "line", "text": media_keep_note(s)})
            note_other_vram_holders(job, s, "music")
            if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
                job.push({"type": "line", "text":
                          f"Generating a {req.duration_seconds:.0f}s track with the native "
                          "ACE-Step runtime..."})
            else:
                job.push({"type": "line", "text":
                          f"Submitting ACE-Step workflow to the music backend "
                          f"({req.duration_seconds:.0f}s track)..."})
            kwargs = {}
            if req.seed is not None:
                kwargs["seed"] = req.seed
            if req.steps is not None:
                kwargs["steps"] = req.steps
            if req.cfg is not None:
                kwargs["cfg"] = req.cfg
            if req.lyrics_strength is not None:
                kwargs["lyrics_strength"] = req.lyrics_strength
            if req.sampler_name is not None:
                kwargs["sampler_name"] = req.sampler_name
            if req.scheduler is not None:
                kwargs["scheduler"] = req.scheduler
            if req.shift is not None:
                kwargs["shift"] = req.shift
            if req.model_overrides:
                kwargs["model_overrides"] = req.model_overrides
            if req.acestep_v1 is not None:
                kwargs["acestep_v1"] = req.acestep_v1.model_dump(exclude_none=True)
            if not _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
                kwargs.update(encoder_values)
                if files:
                    kwargs["images"] = files
                if workflow_inputs:
                    kwargs["workflow_inputs"] = workflow_inputs
                kwargs["owner"] = caller_is_owner

            def _settle(kept, private_now, path: Path = track_path):
                nonlocal track_path
                track_path, stays = gallery.settle(job, "music", path, owner, kept,
                                              private_now)
                return stays

            ok, message = _backend.generate(
                s, req.tags, track_path,
                self_url=self_url,
                instance_token=instance_token,
                write_sidecar=not private(),
                on_progress=lambda t: job.push({"type": "line", "text": t}),
                lyrics=req.lyrics,
                duration_seconds=req.duration_seconds,
                swap=gen_swap,
                cancel_check=lambda: job.cancel_requested,
                placement=placement,
                cancel=lambda: job.cancel(),
                privacy=private,
                leave_nothing=lambda: not keeps(peek=True),
                settle=_settle,
                **kwargs,
            )
            push_missing_models(job, "music", message, model_overrides=req.model_overrides)
            job.push({"type": "line", "text": message})
            if ok:
                job.result = track_path.name
                if held.is_held(track_path):
                    gallery.push_held(job)
            # Recorded before the chat model reload that runs on leaving the block.
            job.mark_outcome("done" if ok else "failed")
        return ok

    job = jobs.start_fn("music", carry_request_privacy(_generate),
                        result_path=out_name,
                        owner=owner)
    return {"job_id": job.id}


@_router.get("/api/music/backend")
async def music_backend():
    """Which music backend generation will use: ``choice`` (configured),
    ``active`` (``auto`` resolved as a job resolves it, with one short probe of
    the configured ComfyUI address) and ``note``; for the native backend also
    ``native`` (see ``backends.native.status``). Reads config, the registry and
    the runtime directory, off the event loop."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )

    def _read():
        from localm.media import backend_choice
        s = backend_choice.refine_auto(_backend.settings(load_config()), "Music")
        out = {"choice": s.get("backend_choice"), "active": s.get("backend"),
               "note": s.get("backend_note"), "warning": s.get("warning")}
        if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            from .backends import native
            out["native"] = native.status(s)
        return out
    try:
        return await run_in_threadpool_bounded(_read, timeout=20.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading the music backend settings timed out: {e}") from e


@_router.get("/api/music/file/{name}",
             dependencies=[Depends(gallery.require_owner("music"))])
async def music_file(name: str):
    path = _music_path(name)
    return FileResponse(str(path), media_type=_AUDIO_TYPES.get(path.suffix.lower(), "audio/flac"),
                        headers=gallery.file_headers(path))


@_router.delete("/api/music/file/{name}",
                dependencies=[Depends(gallery.require_owner("music"))])
async def music_delete(name: str):
    path = _music_path(name)
    sidecar = path.with_suffix(path.suffix + ".json")
    path.unlink()
    if sidecar.is_file():
        sidecar.unlink()
    gallery.forget_owner("music", name)
    return {"status": "deleted", "name": name}


@_router.post("/api/music/file/{name}/move",
              dependencies=[Depends(gallery.require_owner("music"))])
async def music_move(name: str, req: MoveFileRequest, request: Request):
    """Move a generated track (and its sidecar) to a folder on this machine."""
    return gallery.move_out(request, "music", _music_path(name), req.dest,
                            path_formatter(request))


@_router.post("/api/music/file/{name}/rename",
              dependencies=[Depends(gallery.require_owner("music"))])
async def music_rename(name: str, req: RenameFileRequest):
    """Rename a generated track (and its metadata sidecar) in place.

    Mirrors the image plugin's rename: rename_target re-confines the CALLER's
    string to the gallery dir, so a traversal or absolute path is rejected
    rather than escaping it - require_owner proves ownership of the source
    artifact, never authority over the destination path."""
    path = _music_path(name)
    new_name = req.new_name.strip()
    if not new_name:
        raise HTTPException(400, "Empty name")
    if not new_name.lower().endswith(path.suffix.lower()):
        new_name += path.suffix          # keep the extension
    target = media_paths.rename_target("music", path, new_name)
    path.rename(target)
    sidecar = path.with_suffix(path.suffix + ".json")
    if sidecar.is_file():
        sidecar.rename(target.with_suffix(target.suffix + ".json"))
    warning = gallery.rename_owner("music", name, target.name)
    return {"status": "renamed", "name": target.name,
            **({"warning": warning} if warning else {})}


@_router.get("/api/music/history")
async def music_history(request: Request):
    """Generated tracks, newest first, with their sidecar metadata - filtered to
    the caller's own (an admin/owner sees all; unowned/legacy entries stay
    visible to everyone, matching gallery.require_owner)."""
    music_dir = _music_dir()
    show_path = path_formatter(request)
    items = []
    if music_dir.is_dir():
        files = [p for p in music_dir.iterdir()
                 if p.suffix.lower() in (".flac", ".mp3", ".wav", ".ogg")]
        for p in sorted(files, key=lambda f: f.stat().st_mtime,
                        reverse=True)[:100]:
            meta = gallery.read_sidecar("music", p)
            items.append({"name": p.name, "meta": map_strings(meta, show_path),
                          "path": show_path(p),
                          "size_bytes": p.stat().st_size,
                          "mtime": p.stat().st_mtime})
    allowed = set(gallery.owned_names(request, "music", [it["name"] for it in items]))
    return {"tracks": [it for it in items if it["name"] in allowed],
            "held": gallery.held_items(request, "music", show_path)}


@_router.get("/api/music/comfy-models")
async def music_comfy_models(request: Request):
    """Model-file slots the active music workflow exposes (for the Workflow
    panel's model-picker dropdowns), resolved against the live ComfyUI. Reports
    unreachability rather than returning a silently-empty picker.

    Each slot also carries the localm ``model_type`` its loader node holds, the
    declared role it fills (``role_id``/``role_label`` from
    ``host.register_model_role``), and ``installed`` - decided by the SAME rule
    preflight uses to call a model missing, so the picker cannot call a slot fine
    that generation then refuses. ``roles`` reports every declared role including
    ones this workflow has no slot for, and ``registry_models`` lists this box's
    own registered component models by type. Both are answered from the registry,
    so they are returned even when ComfyUI is unreachable - "we could not ask
    ComfyUI" is a different answer from "you have nothing", and the panel stays
    usable when ComfyUI is down.

    Resolution is a blocking urlopen of ComfyUI's multi-MB /object_info (10s
    timeout), so it runs OFF the event loop; inline it stalls every concurrent
    request server-wide while ComfyUI is slow.

    Bounded at a bit over comfy_object_info's own 10s urlopen timeout, which also
    covers the registry read the role join needs. settings() itself is also
    offloaded: it can reach sanitize_comfy_url's blocking DNS lookup. See
    test_comfy_media_routes_offloaded."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.plugins.media_roles import plugin_model_roles
    # Read in the request, not in the worker: this walks the plugin manager's
    # in-memory descriptors (no I/O), and handing app state to a thread is not
    # something to do for a lookup that costs nothing here.
    roles = plugin_model_roles(request.app, "music")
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


@_router.post("/api/music/comfy-launch")
async def music_comfy_launch(request: Request):
    """Start (or confirm) ComfyUI is up for the music plugin, without running a
    generation - backs the Workflow panel's "Launch ComfyUI" button. settings()
    itself is also offloaded (a separate, short budget): it can reach
    sanitize_comfy_url's blocking DNS lookup. See
    test_comfy_media_routes_offloaded.

    Bounded at the SAME comfy_launch_timeout ensure_comfy itself honours, plus a
    buffer."""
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
            _backend.ensure_available, s, timeout=budget)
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
    host.mount_router(make_inputs_router("music", "music", _backend, host))
    host.mount_router(_router)
    # Workflow management (list/upload/select/delete) for the Music page, scoped
    # to this plugin's capability.
    from localm.media_workflows import make_workflow_router, migrate_legacy_override
    host.mount_router(make_workflow_router("music"))
    from localm.media.native_models import make_music_router
    host.mount_router(make_music_router(_backend))
    from localm.media.native_workflows import make_router as make_native_workflow_router
    host.mount_router(make_native_workflow_router("music"))
    # One-time: rescue any legacy personal override left INSIDE the package
    # (localm/music_gen/ace_workflow_local.json) into home/workflows, which
    # survives a self-update (the localm/ dir is whole-tree-replaced). No-op when absent.
    migrate_legacy_override("music")

    # Register model roles
    from localm.plugins.contract import ModelRoleDescriptor
    host.register_model_role(ModelRoleDescriptor("music-unet", "Diffusion model (UNet)", "diffusion-unet"))
    host.register_model_role(ModelRoleDescriptor("music-clip", "Text encoder (CLIP)", "text-encoder", required=False))
    host.register_model_role(ModelRoleDescriptor("music-vae", "VAE", "vae", required=False))

    # "On app start" readiness check (one of the 5 trigger points ComfyUI
    # status gets checked at - see comfy_client.py's readiness-cache
    # docstring): fire-and-forget, does not block plugin registration or
    # attempt to launch ComfyUI.
    from localm.media.comfy_client import warm_comfy_status_async
    warm_comfy_status_async()


def unregister() -> None:
    pass
