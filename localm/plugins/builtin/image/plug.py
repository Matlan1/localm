# SPDX-License-Identifier: AGPL-3.0-or-later
"""Image plugin: ComfyUI image generation + a gallery for the chat surface.

Routes (mounted by the engine, auto-scoped to the ``image`` capability):
  POST   /api/imagine                       - generate an image (background job)
  POST   /api/imagine/import-params         - read generation parameters out of an
                                              uploaded PNG or sidecar (nothing saved)
  POST   /v1/images/generations             - OpenAI-compatible: generate and
                                              return the image(s) in the response
  GET    /api/imagine/history               - generated images, newest first
  GET    /api/imagine/file/{name}           - serve a generated image
  DELETE /api/imagine/file/{name}           - delete an image (+ sidecar)
  POST   /api/imagine/file/{name}/move      - move an image to a folder
  POST   /api/imagine/file/{name}/rename    - rename an image in place
  POST   /api/imagine/file/{name}/upscale   - upscale an image with a registered
                                              ESRGAN model (background job; native
                                              backend)

Generation runs as a background job streamed through the kernel's /api/jobs/*
SSE endpoint. It does not require the GUI: the job registry is created by
``attach_engine``, so a headless ``localm serve`` can generate too.
The one thing it needs is this server's OWN address, for the chat/media
VRAM handover; ``resolve_self_url`` derives that from the advertised bind
coordinates when the GUI never published ``.self_url``, and the generate route
503s with that specific reason if it genuinely cannot be determined. The backend
is selected per-plugin (default ComfyUI) and reads this plugin's own config -
see backend.py. Ships DISABLED by default.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import shutil
import tempfile
import threading
from typing import Any
import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from localm.image_gen.comfy import is_safe_lora_name
from localm.inference.http_server import (
    _resolve_disconnect_poll, path_formatter, principal_id,
)
from localm.audit import carry_request_privacy
from localm.media import gallery, held
from localm.media import paths as media_paths
from localm.media import request_inputs
from localm.media.native_models import (
    MAX_BATCH, MAX_EMBEDDINGS, MAX_LORAS, MAX_REF_IMAGES, ControlChoice, HiresChoice, LoraChoice,
    check_generation_extras, check_image_inputs, check_request, validate_addons,
    validate_upscaler,
)
from localm.plugins.media_config import (
    keep_check, media_keep_check, media_session_is_private, range_refusal,
)
from localm.pathscrub import map_strings
from localm.jobmanager import frame_event
from localm.selfclient import resolve_self_url
from localm.settings_schema import NATIVE_STEPS_MAX
from localm.vram import media_handover_job, restore_chat_after_media
from . import backend as _backend

_router = APIRouter()


class ImagineRequest(BaseModel):
    prompt: str
    negative_prompt: str | None = None
    seed: int | None = None
    guidance: float | None = Field(None, allow_inf_nan=False)
    cfg: float | None = Field(None, allow_inf_nan=False)          # negative-prompt CFG scale; no effect without one
    input_image: str | None = None    # path on this machine (img2img)
    # {input: path} files for the workflow's own image loaders: a loader's node
    # id, its title or a role (start_image, end_image). ComfyUI only.
    images: dict[str, str] | None = None
    # {node_id: {input_name: value}} the workflow's own fields (ComfyUI only).
    workflow_inputs: dict[str, dict[str, Any]] | None = None
    denoise: float | None = Field(None, allow_inf_nan=False)
    steps: int | None = None                  # native backend only; None keeps the model default
    clip_skip: int | None = None              # native backend only; None keeps the model default
    # {node_id: {input_name: value}} - see comfy_client.workflow_model_slots /
    # apply_model_overrides. Picked from the Workflow panel's model dropdowns.
    model_overrides: dict[str, dict[str, str]] | None = None
    lora_name: str | None = None              # from the live LoRA picker, or None
    lora_strength_model: float | None = Field(None, allow_inf_nan=False)  # None keeps generate_image()'s default (1.0)
    lora_strength_clip: float | None = Field(None, allow_inf_nan=False)   # None keeps generate_image()'s default (0.5)
    size: str | None = None                   # WIDTHxHEIGHT, or None for the backend's default
    # Native backend only: {"model"|slot: registered name or "" for automatic}
    # laid over Settings > Media > Image for this job, and registered LoRAs.
    native_models: dict[str, str] | None = None
    loras: list[LoraChoice] | None = Field(default=None, max_length=MAX_LORAS)
    # Native backend only: images per job (image i uses seed + i), a sampler and
    # scheduler by library name, and a hires-fix pass.
    batch: int = Field(default=1, ge=1, le=MAX_BATCH)
    sample_method: str | None = None
    scheduler: str | None = None
    hires: HiresChoice | None = None
    # Native backend only. Images are data URLs (PNG, JPEG or WebP):
    # input_image_data replaces input_image (the mask editor's base image),
    # mask repaints its white area, ref_images feed edit models; control names a
    # registered ControlNet with its control image; embeddings name registered
    # textual-inversion embeddings.
    input_image_data: str | None = None
    mask: str | None = None
    ref_images: list[str] | None = Field(default=None, max_length=MAX_REF_IMAGES)
    control: ControlChoice | None = None
    embeddings: list[str] | None = Field(default=None, max_length=MAX_EMBEDDINGS)


class MoveFileRequest(BaseModel):
    dest: str                         # destination directory on this machine


class RenameFileRequest(BaseModel):
    new_name: str                     # new basename (extension kept)


class UpscaleRequest(BaseModel):
    upscaler: str                     # a registered upscaler model's name


def _images_dir() -> Path:
    return media_paths.gallery_dir(media_paths.IMAGE_DIR_NAME)


def _image_path(name: str) -> Path:
    return media_paths.media_file("image", _images_dir(), name, "image")


MAX_STEPS = NATIVE_STEPS_MAX
MAX_CLIP_SKIP = 12


def _validate_sampling(req: ImagineRequest) -> None:
    """A 422 for a denoise outside its ``media_config.REQUEST_RANGES`` range, a 400
    for steps or clip skip outside ``1..MAX_STEPS`` / ``1..MAX_CLIP_SKIP``."""
    refused = range_refusal(denoise=req.denoise)
    if refused:
        raise HTTPException(422, refused)
    if req.steps is not None and not (1 <= req.steps <= MAX_STEPS):
        raise HTTPException(400, f"Steps must be between 1 and {MAX_STEPS}")
    if req.clip_skip is not None and not (1 <= req.clip_skip <= MAX_CLIP_SKIP):
        raise HTTPException(400, f"Clip skip must be between 1 and {MAX_CLIP_SKIP}")


def _validate_lora_name(raw: str) -> str:
    """HTTP-layer wrapper over ``comfy.is_safe_lora_name`` - a 400 up front,
    before this route's VRAM-swap/background-job dance ever starts, rather
    than a job that fails partway through with the same message. That shared
    predicate (not a route-local copy) is also enforced again inside
    ``_build_image_workflow`` itself, so the coder agent's ``generate_image``
    tool and any other caller that reaches ``comfy.generate_image`` directly -
    bypassing this route entirely - cannot skip the check either."""
    name = raw.strip()
    if not is_safe_lora_name(name):
        raise HTTPException(400, "Invalid LoRA name")
    return name


_IMAGE_INPUT_KEYS = ("init_image_data", "mask_image", "ref_images", "control_image")


def _make_generate(req, *, input_image, lora_name, out_path, owner, self_url,
                   instance_token, width=None, height=None, in_gallery=True,
                   native_choice=None, native_loras=None, native_extras=None,
                   withhold_on_trace=False, keeps=None, files=None,
                   workflow_inputs=None, caller_is_owner=False):
    """The background-job body for one image generation of ``req`` into
    ``out_path``: backend availability, VRAM handover, generation, and the
    chat-model reload on every exit path. ``width``/``height`` are forwarded to
    the backend only when both are set. ``in_gallery=False`` skips recording
    ``out_path`` as a gallery artifact owned by ``owner``. ``native_choice``
    and ``native_loras`` (from ``native_models.check_request``) and
    ``native_extras`` (``native_models.check_generation_extras``) apply to the
    native backend only; a ComfyUI job given any of them is refused.
    ``withhold_on_trace`` is passed to the backend facade's ``generate``: the
    file is handed to the caller as it is, so a failed metadata strip or
    ComfyUI-copy removal fails the job. ``keeps`` (``media_keep_check``), when
    given, is asked when the job starts and when each image is written:
    ``out_path`` is then only a name, kept in the gallery when every answer is
    True and held while localm runs otherwise. ``files`` (``{key: Path}``),
    ``workflow_inputs`` and ``caller_is_owner`` go to a ComfyUI workflow's own
    inputs; a native job given files or workflow fields is refused."""
    extras = native_extras or {}
    saved_names: list = []
    held_names: list = []
    left: list = []
    fixed_path = out_path

    def kept(peek=False):
        return in_gallery if keeps is None else keeps(peek)

    def private():
        return not kept(peek=True) or media_session_is_private()

    def _generate(job):
        from localm.config import load_config
        out_path = (fixed_path if keeps is None
                    else gallery.job_output_path(job, "image", fixed_path.name, kept()))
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
            refused = (request_inputs.native_refusal(files=files or {},
                                                     workflow_inputs=workflow_inputs,
                                                     start_keys=())
                       or native.refusal(model_overrides=req.model_overrides,
                                         lora_name=lora_name, width=width, height=height,
                                         **extras))
            if refused:
                job.push({"type": "line", "outcome": True, "text": refused})
                return False
            s = _backend.apply_job_choice(s, native_choice or {}, _cfg)
            refused = (native.input_refusal(s, input_image=input_image, **extras)
                       or native.lora_refusal(
                           s, ([{"name": lora_name}] if lora_name else [])
                           + list(native_loras or [])))
            if refused:
                if refused == native.NO_LLM_VISION_21:
                    from localm.media import native_offer
                    native_offer.push_missing(job, native_offer.vision_encoder(), refused)
                job.push({"type": "line", "outcome": True, "text": refused})
                return False
        elif native_loras:
            job.push({"type": "line", "text":
                      "Several LoRAs per job apply to the native backend; with ComfyUI "
                      "use the LoRA picker."})
            return False
        elif any(extras.get(k) for k in _IMAGE_INPUT_KEYS) or (native_choice or {}).get(
                "control_net") or (native_choice or {}).get("embeddings"):
            job.push({"type": "line", "outcome": True, "text":
                      "Masks, reference images, ControlNet and embeddings apply to the "
                      "native backend; with ComfyUI use a workflow that has image inputs "
                      "for them and give each file in that input's field (or as "
                      "\"images\" in the API request)."})
            return False
        elif (extras.get("sample_method") or extras.get("scheduler") or extras.get("hires")
              or extras.get("batch", 1) > 1):
            job.push({"type": "line", "text":
                      "Batch count, sampler, scheduler and hires fix apply to the native "
                      "backend; with ComfyUI set them in the workflow."})
            return False
        if ((req.steps is not None and not _backend.supports(s, "SUPPORTS_STEPS"))
                or (req.clip_skip is not None
                    and not _backend.supports(s, "SUPPORTS_CLIP_SKIP"))):
            job.push({"type": "line", "outcome": True, "text":
                      "Steps and clip skip apply to the native backend; ComfyUI uses the "
                      "values in its workflow."})
            return False
        ok, msg = _backend.ensure_available(
            s, on_progress=lambda t: job.push({"type": "line", "text": t}))
        if not ok and _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            from localm.media import native_offer
            from .backends import native
            native_offer.push_missing(job, native_offer.job_missing("image", native, s), msg)
        from localm.media.comfy_client import push_missing_models, push_not_running
        push_not_running(job, msg)
        job.push({"type": "line", "outcome": not ok, "text": msg})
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
            # applied inside generate_image; notice is what to tell the user.
            placement, notice = resolve_media_placement(_cfg, s["api_url"])
            if notice:
                job.push({"type": "line", "text": notice})
        elif _cfg.get("comfy_gpu_placement"):
            job.push({"type": "line", "text":
                      "Per-component GPU placement applies to ComfyUI only; the native "
                      "backend loads each model on one GPU."})
        if release_other_native_media(job, s, "image").cancelled:
            return False
        swap = decide_media_swap(s)
        # The gate above reads COMBINED free VRAM across a configured GPU split,
        # but each media model component loads WHOLE onto ONE card (localm ORDERS the
        # cards via --default-device, never masks - the model still lands on one). When
        # the card actually chosen cannot hold it, swap anyway: unloading the chat model
        # frees VRAM on every split card, including that one.
        shortfall = media_single_device_shortfall(s)
        if shortfall and not swap:
            swap = True
            job.push({"type": "line", "text":
                      f"GPU {shortfall['index']} has "
                      f"{shortfall['free'] / 1024 ** 3:.1f} GB free, but this job "
                      f"needs {shortfall['needed'] / 1024 ** 3:.1f} GB on a single "
                      "card - unloading the chat model first."})
        with restore_chat_after_media(job, self_url, s, _backend, "image", instance_token,
                                      swapped=swap):
            gen_swap = False
            if swap:
                # Unload here (authenticated + logged) so the chat model is actually
                # gone before FLUX loads; fall back to the backend's own unload only
                # if this one could not reach the server.
                if not unload_chat_for_media(job, self_url, "image", instance_token):
                    gen_swap = True
            else:
                job.push({"type": "line", "text": media_keep_note(s)})
            note_other_vram_holders(job, s, "image")
            if _backend.supports(s, "NEEDS_COMFY_SERVER"):
                job.push({"type": "line", "text": "Submitting workflow to the image backend..."})
            size_kwargs = ({"width": width, "height": height}
                           if width is not None and height is not None else {})

            def _decide():
                kept_now = kept()
                return kept_now, not kept_now or media_session_is_private()

            def _on_saved(path, decision=None):
                if in_gallery:
                    path, stays = gallery.settle(job, "image", path, owner,
                                                 *(decision or _decide()))
                    left.extend([stays] if stays else [])
                saved_names.append(path.name)
                if held.is_held(path):
                    held_names.append(path.name)
                if len(saved_names) == 1:
                    job.result = path.name
                job.push({"type": "image", "name": path.name})

            def _settle(*decision):
                if not saved_names:
                    _on_saved(out_path, decision)
                return "\n".join(left)
            native_kwargs = ({**{k: v for k, v in extras.items() if v is not None},
                              "on_saved": _on_saved,
                              "on_queue_state": lambda state: job.progress(phase=state)}
                             if _backend.supports(s, "SUPPORTS_JOB_OPTIONS") else {})
            ok, message = _backend.generate(
                s, req.prompt, out_path,
                self_url=self_url,
                instance_token=instance_token,
                # privacy mode: no sidecar (the image's own metadata is stripped
                # in every mode)
                write_sidecar=not private(),
                guidance=req.guidance,
                cfg=req.cfg,
                negative_prompt=req.negative_prompt,
                seed=req.seed,
                input_image=input_image,
                denoise=req.denoise,
                model_overrides=req.model_overrides,
                **({"images": files or None, "workflow_inputs": workflow_inputs,
                    "owner": caller_is_owner}
                   if not _backend.supports(s, "SUPPORTS_JOB_OPTIONS") else {}),
                lora_name=lora_name,
                lora_strength_model=req.lora_strength_model,
                lora_strength_clip=req.lora_strength_clip,
                swap=gen_swap,
                cancel_check=lambda: job.cancel_requested,
                placement=placement,
                on_progress=lambda t: job.push({"type": "line", "text": t}),
                **size_kwargs,
                **({"loras": native_loras} if native_loras else {}),
                **native_kwargs,
                **({"steps": req.steps}
                   if _backend.supports(s, "SUPPORTS_STEPS") else {}),
                **({"clip_skip": req.clip_skip}
                   if _backend.supports(s, "SUPPORTS_CLIP_SKIP") else {}),
                **({"on_preview": lambda p: job.push(frame_event(p))}
                   if _backend.supports(s, "SUPPORTS_JOB_OPTIONS") else {}),
                cancel=lambda: job.cancel(),
                privacy=private,
                withhold_on_trace=withhold_on_trace,
                leave_nothing=lambda: not kept(peek=True),
                settle=_settle,
            )
            push_missing_models(job, "image", message, model_overrides=req.model_overrides, lora_name=lora_name)
            job.push({"type": "line", "outcome": True, "text": message})
            if in_gallery and held_names:
                gallery.push_held(job)
            # Recorded before the chat model reload that runs on leaving the block.
            job.mark_outcome("done" if ok else "failed")
        return ok
    return media_handover_job(_generate)


async def _check_native_inputs(req: ImagineRequest, choice: dict, extras: dict):
    """*choice* and *extras* with the request's images (decoded in a worker
    thread, ``check_image_inputs``) and its ControlNet and embeddings
    (``validate_addons``) added. A bad one is a 400."""
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    if not (req.input_image_data or req.mask or req.ref_images or req.control
            or req.embeddings):
        return choice, extras
    try:
        addons = validate_addons(req.control, req.embeddings)
        images = await run_in_threadpool_bounded(
            lambda: check_image_inputs(input_image=req.input_image,
                                       input_image_data=req.input_image_data, mask=req.mask,
                                       ref_images=req.ref_images, control=req.control),
            timeout=30.0)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading the images timed out: {e}") from e
    choice = dict(choice or {})
    if addons["control_net"]:
        choice["control_net"] = addons["control_net"]
    if addons["embeddings"]:
        choice["embeddings"] = addons["embeddings"]
    extras = dict(extras, init_image_data=images["init_image"], mask_image=images["mask"],
                  ref_images=images["ref_images"] or None,
                  control_image=images["control_image"],
                  control_strength=addons["control_strength"],
                  control_preprocess=addons["control_preprocess"])
    return choice, extras


@_router.post("/api/imagine")
async def imagine(req: ImagineRequest, request: Request):
    if not req.prompt.strip():
        raise HTTPException(400, "Empty prompt")
    from localm.debuglog import logger
    logger.info("imagine: %d-char prompt", len(req.prompt))
    input_image = None
    if req.input_image:
        input_image = media_paths.confined_input_image(req.input_image,
                                                       gallery.may_use(request))
    files = request_inputs.confined_files(req.images, {}, gallery.may_use(request))
    workflow_inputs = request_inputs.check_workflow_inputs(req.workflow_inputs)
    caller_is_owner = bool(_host is not None and _host.caller_is_owner(request))
    lora_name = _validate_lora_name(req.lora_name) if req.lora_name else None
    _validate_sampling(req)
    width, height = parse_image_size(req.size) or (None, None)
    native_choice, native_loras = check_request(req.native_models, req.loras, "image")
    native_extras = check_generation_extras(req.sample_method, req.scheduler, req.hires,
                                            req.batch)
    native_choice, native_extras = await _check_native_inputs(req, native_choice, native_extras)

    # Any app built through attach_engine has a background-job registry, so
    # reaching this branch means the router was mounted on an app that never ran
    # it. That is a construction error, answered with a clean 503 rather than an
    # unguarded AttributeError and an opaque 500.
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(503, "Image generation needs this server's "
                                 "background job registry, which is "
                                 "unavailable.")
    # A headless server may not know its OWN address, which the VRAM handover
    # below needs (self_request raises on an empty base_url). Gate on that and
    # say so.
    self_url = resolve_self_url(request.app)
    if not self_url:
        raise HTTPException(503, "Image generation needs this server's own "
                                 "address to free VRAM first, and it could not "
                                 "be determined.")
    # Threaded through to the VRAM handover below so it authenticates on a
    # keyless server too - see selfclient.self_request's docstring.
    instance_token = getattr(request.app.state, "instance_token", None)

    out_path = Path(f"{time.strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}.png")
    owner = principal_id(request)

    job = jobs.start_fn(
        "imagine",
        carry_request_privacy(_make_generate(
            req, keeps=media_keep_check(request), input_image=input_image, lora_name=lora_name,
            out_path=out_path, owner=owner, self_url=self_url,
            instance_token=instance_token, width=width, height=height,
            native_choice=native_choice, native_loras=native_loras,
            native_extras=native_extras, files=files, workflow_inputs=workflow_inputs,
            caller_is_owner=caller_is_owner)),
        result_path=out_path.name, owner=owner)
    return {"job_id": job.id}


@_router.get("/api/imagine/backend")
async def imagine_backend():
    """Which image backend generation will use: ``choice`` (configured),
    ``active`` (``auto`` resolved as a job resolves it, with one short probe of
    the configured ComfyUI address) and
    ``note``; for the native backend also ``native`` (see
    ``backends.native.status``). Reads config, the registry and the runtime
    directory, off the event loop."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )

    def _read():
        from localm.media import backend_choice
        s = backend_choice.refine_auto(_backend.settings(load_config()), "Image")
        out = {"choice": s.get("backend_choice"), "active": s.get("backend"),
               "note": s.get("backend_note"), "warning": s.get("warning")}
        if _backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
            from .backends import native
            out["native"] = native.status(s)
        return out
    try:
        return await run_in_threadpool_bounded(_read, timeout=20.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading the image backend settings timed out: {e}") from e


@_router.post("/api/imagine/import-params")
async def imagine_import_params(request: Request):
    """Generation parameters read from the request body: a PNG (localm,
    A1111 or ComfyUI text chunks) or a localm ``.json`` sidecar. Returns
    ``{"source", "params", "notes"}``; the upload is parsed in memory and not
    stored."""
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.media import image_params
    limit = image_params.MAX_IMPORT_BYTES
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise HTTPException(413, "The file is too large to read parameters from.")
    chunks, size = [], 0
    async for part in request.stream():
        size += len(part)
        if size > limit:
            raise HTTPException(413, "The file is too large to read parameters from.")
        chunks.append(part)
    if not size:
        raise HTTPException(400, "Send the image or sidecar file as the request body.")
    try:
        return await run_in_threadpool_bounded(
            image_params.params_from_bytes, b"".join(chunks), timeout=20.0)
    except image_params.ImageParamsError as e:
        raise HTTPException(422, str(e)[:1].upper() + str(e)[1:]) from e
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading the file timed out: {e}") from e


MAX_IMAGES_PER_REQUEST = 4
MIN_IMAGE_SIDE = 64
MAX_IMAGE_SIDE = 2048
MAX_IMAGE_PIXELS = 2048 * 2048
MAX_PROMPT_CHARS = 32000
_SIZE_RE = re.compile(r"^(\d{1,5})x(\d{1,5})$")


class ImageGenerationRequest(BaseModel):
    """Body of ``POST /v1/images/generations``. ``model``, ``quality``,
    ``style`` and ``user`` are accepted and ignored: the image model is the one
    the active workflow loads. Unknown fields are ignored."""
    prompt: str
    model: str | None = None
    n: int = Field(1, ge=1, le=MAX_IMAGES_PER_REQUEST)
    size: str | None = None
    response_format: str | None = None
    output_format: str | None = None


def parse_image_size(size: str | None) -> tuple[int, int] | None:
    """``(width, height)`` for a ``WIDTHxHEIGHT`` size, or None for "auto" or no
    size (the workflow's own size). Raises ``HTTPException`` (400) for a size
    outside ``MIN_IMAGE_SIDE``..``MAX_IMAGE_SIDE`` per side, off a multiple of 8,
    or over ``MAX_IMAGE_PIXELS`` in total."""
    if size is None or size.strip().lower() in ("", "auto"):
        return None
    m = _SIZE_RE.match(size.strip().lower())
    if not m:
        raise HTTPException(
            400, f"size must be 'auto' or WIDTHxHEIGHT such as '1024x1024' (got {size!r}).")
    w, h = int(m.group(1)), int(m.group(2))
    if not (MIN_IMAGE_SIDE <= w <= MAX_IMAGE_SIDE and MIN_IMAGE_SIDE <= h <= MAX_IMAGE_SIDE):
        raise HTTPException(
            400, f"size sides must be between {MIN_IMAGE_SIDE} and {MAX_IMAGE_SIDE} pixels (got {size!r}).")
    if w % 8 or h % 8:
        raise HTTPException(400, f"size sides must be multiples of 8 (got {size!r}).")
    if w * h > MAX_IMAGE_PIXELS:
        raise HTTPException(
            400, f"size is too large: at most {MAX_IMAGE_PIXELS} pixels in total (got {size!r}).")
    return w, h


def _is_private_session() -> bool:
    return media_session_is_private()


CANCEL_SETTLE_SECONDS = 30.0
JOB_POLL_SECONDS = 1.0


async def _await_job(job, request: Request) -> tuple[str, str]:
    """Wait for a background job to end and return ``(status, reason)``:
    the text of the last ``line`` event flagged ``outcome``, else of the last
    ``line`` event.

    When the client goes away while it runs, cancels the job, waits up to
    ``CANCEL_SETTLE_SECONDS`` for it to finish writing and stop, then raises
    ``asyncio.CancelledError``.

    The disconnect poll runs every ``JOB_POLL_SECONDS`` whether the job is
    silent or streaming line events."""
    queue = job.subscribe()
    poll = _resolve_disconnect_poll(request)
    last_line = ""
    outcome = ""
    deadline = None
    next_poll = time.monotonic() + JOB_POLL_SECONDS
    try:
        while True:
            event = None
            try:
                event = await asyncio.wait_for(queue.get(), timeout=JOB_POLL_SECONDS)
            except TimeoutError:
                pass
            if event is not None:
                kind = event.get("type")
                if kind == "line":
                    text = event.get("text", "")
                    last_line = text if isinstance(text, str) else str(text)
                    if event.get("outcome"):
                        outcome = last_line
                elif kind == "end":
                    if deadline is not None:
                        raise asyncio.CancelledError()
                    return str(event.get("status", "failed")), outcome or last_line
            now = time.monotonic()
            if deadline is None:
                if now >= next_poll:
                    next_poll = now + JOB_POLL_SECONDS
                    if poll is not None and await poll():
                        job.cancel()
                        deadline = time.monotonic() + CANCEL_SETTLE_SECONDS
            elif now >= deadline:
                raise asyncio.CancelledError()
    finally:
        job.unsubscribe(queue)


def _remove_tree_when_idle(path: Path, jobs: list) -> None:
    """Remove a private generation directory once every job in ``jobs`` has
    stopped writing: at once when they all have, otherwise from a background
    thread that waits for them (at most ``CANCEL_SETTLE_SECONDS`` * 20) and logs a
    warning if the directory still cannot be removed."""
    def _idle() -> bool:
        return all(getattr(j, "finished_at", None) is not None for j in jobs)

    if _idle():
        _remove_tree(path)
        return

    def _later() -> None:
        deadline = time.monotonic() + CANCEL_SETTLE_SECONDS * 20
        while not _idle() and time.monotonic() < deadline:
            time.sleep(max(JOB_POLL_SECONDS / 2, 0.01))
        try:
            _remove_tree(path)
        except HTTPException:
            pass

    threading.Thread(target=_later, name="localm-image-cleanup", daemon=True).start()


def _remove_tree(path: Path) -> None:
    """Delete a private generation directory, failing loudly if any file stays."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("could not remove the private image directory %s: %s", path, e)
        raise HTTPException(
            500, "The generated image could not be removed from disk after it was "
                 "read, so it was not returned (privacy mode keeps no image on disk)."
        ) from e


def _outcome_warnings(outcome: str) -> list:
    """The WARNING lines of a finished job's outcome *outcome*: every
    non-empty line after the first (the first says where the file was saved)."""
    return [line.strip() for line in (outcome or "").splitlines()[1:] if line.strip()]


@_router.post("/v1/images/generations")
async def create_image(req: ImageGenerationRequest, request: Request):
    """OpenAI-compatible image generation: runs the same job as ``/api/imagine``
    and returns the finished image(s) in the response.

    Outside privacy mode each image is kept in the gallery (with its sidecar); an
    image written after the session turned private is returned as ``b64_json`` with
    a warning and kept nowhere, and so are the ones after it.
    ``response_format`` defaults to ``url`` when an API key is configured (the
    URL is the gallery file route, fetched with the same key) and to
    ``b64_json`` when none is, where ``url`` is a 400. In privacy mode nothing
    is kept: the image is generated into a private directory, returned as
    ``b64_json`` (the default there; ``url`` is a 400) and the directory is
    deleted before the response is sent. A generated file whose metadata could
    not be stripped, or whose ComfyUI copy could not be removed, is not
    returned: the request fails with 502. The response carries ``warnings``
    for any other warning the generation reported, and when a gallery image's
    owner could only be held in memory."""
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(400, "Empty prompt")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, f"prompt is too long (max {MAX_PROMPT_CHARS} characters).")
    size = parse_image_size(req.size)
    if req.output_format is not None and req.output_format.strip().lower() != "png":
        raise HTTPException(400, "output_format must be 'png': this server writes PNG images.")
    private = _is_private_session()
    from localm.auth import any_key_configured
    url_servable = not private and any_key_configured()
    fmt = (req.response_format or ("url" if url_servable else "b64_json")).strip().lower()
    if fmt not in ("url", "b64_json"):
        raise HTTPException(400, "response_format must be 'url' or 'b64_json' "
                                 f"(got {req.response_format!r}).")
    if fmt == "url" and private:
        raise HTTPException(
            400, "response_format 'url' needs the image kept on disk, and session mode "
                 "'privacy' keeps none: request 'b64_json' instead.")
    if fmt == "url" and not url_servable:
        raise HTTPException(
            400, "response_format 'url' needs an API key: the gallery file route cannot "
                 "be fetched without one while no key is configured. Request 'b64_json', "
                 "or create a key with 'localm key create'.")

    from localm.debuglog import logger
    logger.info("v1 images: %d-char prompt, n=%d", len(prompt), req.n)
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(503, "Image generation needs this server's "
                                 "background job registry, which is "
                                 "unavailable.")
    self_url = resolve_self_url(request.app)
    if not self_url:
        raise HTTPException(503, "Image generation needs this server's own "
                                 "address to free VRAM first, and it could not "
                                 "be determined.")
    instance_token = getattr(request.app.state, "instance_token", None)
    owner = principal_id(request)
    gen_req = ImagineRequest(prompt=prompt, guidance=None, cfg=None, denoise=None,
                             lora_strength_model=None, lora_strength_clip=None)
    keeps = keep_check(lambda: not _is_private_session())
    width, height = size if size else (None, None)

    show = path_formatter(request)
    private_dir = None
    started_jobs = []
    items = []
    warnings = []
    try:
        base_url = str(request.base_url).rstrip("/")
        for _ in range(req.n):
            private = private or not keeps()
            if private and private_dir is None:
                try:
                    private_dir = Path(tempfile.mkdtemp(prefix="api-", dir=held.folder("image")))
                except OSError as e:
                    raise HTTPException(
                        500, f"The folder for the generated image cannot be used: {show(e)}"
                    ) from e
            out_dir = private_dir if private_dir is not None else _images_dir()
            out_path = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}.png"
            job = jobs.start_fn(
                "imagine",
                carry_request_privacy(_make_generate(
                    gen_req, input_image=None, lora_name=None,
                    out_path=out_path, owner=owner, self_url=self_url,
                    instance_token=instance_token, width=width,
                    height=height, in_gallery=not private,
                    keeps=None if private else keeps,
                    withhold_on_trace=True)),
                result_path=out_path.name, owner=owner)
            started_jobs.append(job)
            status, last_line = await _await_job(job, request)
            if status == "cancelled":
                raise HTTPException(409, "The image generation was cancelled.")
            if not private and status == "done":
                out_path = next((p for d in media_paths.media_dirs("image")
                                 if (p := d / out_path.name).is_file()), out_path)
            if status != "done" or not out_path.is_file():
                raise HTTPException(
                    502, "Image generation failed: "
                         + (show(last_line) if last_line else "no reason was reported"))
            warnings.extend(show(line) for line in _outcome_warnings(last_line))
            turned_private = not private and held.is_held(out_path)
            private = private or turned_private
            if not private:
                held_warning = gallery.held_stamp_warning("image", out_path.name)
                if held_warning:
                    warnings.append(held_warning)
            if fmt == "b64_json" or private:
                loop = asyncio.get_running_loop()
                data = await loop.run_in_executor(None, out_path.read_bytes)
                items.append({"b64_json": base64.b64encode(data).decode("ascii")})
                if fmt == "url":
                    warnings.append("The session turned private: the image is in this "
                                    "response only, as b64_json.")
            else:
                items.append({"url": f"{base_url}/api/imagine/file/{out_path.name}"})
            if turned_private:
                await imagine_delete(out_path.name)
    finally:
        if private_dir is not None:
            _remove_tree_when_idle(private_dir, started_jobs)
    return {"created": int(time.time()), "data": items,
            **({"warnings": warnings} if warnings else {})}


@_router.get("/api/imagine/file/{name}",
             dependencies=[Depends(gallery.require_owner("image"))])
async def imagine_file(name: str):
    path = _image_path(name)
    return FileResponse(str(path), media_type="image/png", headers=gallery.file_headers(path))


@_router.delete("/api/imagine/file/{name}",
                dependencies=[Depends(gallery.require_owner("image"))])
async def imagine_delete(name: str):
    path = _image_path(name)
    sidecar = path.with_suffix(path.suffix + ".json")
    path.unlink()
    if sidecar.is_file():
        sidecar.unlink()
    gallery.forget_owner("image", name)
    return {"status": "deleted", "name": name}


@_router.post("/api/imagine/file/{name}/move",
              dependencies=[Depends(gallery.require_owner("image"))])
async def imagine_move(name: str, req: MoveFileRequest, request: Request):
    """Move a generated image (and its sidecar) to a folder on this machine."""
    return gallery.move_out(request, "image", _image_path(name), req.dest,
                            path_formatter(request))


@_router.post("/api/imagine/file/{name}/rename",
              dependencies=[Depends(gallery.require_owner("image"))])
async def imagine_rename(name: str, req: RenameFileRequest):
    """Rename a generated image (and its metadata sidecar) in place."""
    path = _image_path(name)
    new_name = req.new_name.strip()
    if not new_name:
        raise HTTPException(400, "Empty name")
    if not new_name.lower().endswith(path.suffix.lower()):
        new_name += path.suffix          # keep the extension
    target = media_paths.rename_target("image", path, new_name)
    path.rename(target)
    sidecar = path.with_suffix(path.suffix + ".json")
    if sidecar.is_file():
        sidecar.rename(target.with_suffix(target.suffix + ".json"))
    warning = gallery.rename_owner("image", name, target.name)
    return {"status": "renamed", "name": target.name,
            **({"warning": warning} if warning else {})}


_UPSCALE_DROPPED_META = ("upscaled", "batch", "elapsed_seconds", "created")


def _make_upscale(*, source, upscaler, name, keeps, owner, self_url, instance_token,
                  extra_meta):
    """The background-job body that upscales the image ``source`` into a new image
    ``name``, in the gallery or held while localm runs (``keeps``, see
    ``_make_generate``): runtime check, VRAM handover, upscaling, and the
    chat-model reload on every exit path."""

    def _upscale(job):
        from localm.config import load_config
        out_path = gallery.job_output_path(job, "image", name, keeps())
        if out_path is None:
            return False
        _cfg = load_config()
        s = _backend.prepare_for_job(_backend.settings(_cfg), _cfg)
        for note in (s.get("warning"), s.get("backend_note")):
            if note:
                job.push({"type": "line", "text": note})
        if not _backend.supports(s, "SUPPORTS_UPSCALE"):
            job.push({"type": "line", "outcome": True, "text":
                      "Upscaling a gallery image needs the native image backend."})
            return False

        def say(text):
            job.push({"type": "line", "text": text})
        from .backends import native
        ok, msg = native.ensure_upscaler_available(s, on_progress=say)
        job.push({"type": "line", "outcome": not ok, "text": msg})
        if not ok:
            return False
        estimate = native.upscaler_vram_estimate_bytes(upscaler)
        if estimate:
            s["vram_estimate_bytes"] = estimate
        from localm.vram import (decide_media_swap, media_single_device_shortfall,
                                 note_other_vram_holders, release_other_native_media,
                                 unload_chat_for_media)
        if release_other_native_media(job, s, "image").cancelled:
            return False
        swap = decide_media_swap(s) or bool(media_single_device_shortfall(s))
        with restore_chat_after_media(job, self_url, s, _backend, "image", instance_token,
                                      swapped=swap):
            if swap and not unload_chat_for_media(job, self_url, "image", instance_token):
                say("Could not unload the chat model - the upscaler may run low on VRAM.")
            note_other_vram_holders(job, s, "image")
            final: list = []

            def _on_saved(path):
                kept = keeps()
                path, stays = gallery.settle(job, "image", path, owner, kept,
                                             not kept or media_session_is_private())
                final.append(path)
                if stays:
                    say(stays)

            with held.run(lambda: not keeps(peek=True), lambda: job.cancel()) as ending:
                ok, message = native.upscale(
                    s, source, upscaler, out_path, extra_meta=extra_meta,
                    write_sidecar=keeps(peek=True) and not media_session_is_private(),
                    cancel_check=lambda: job.cancel_requested or ending(),
                    on_progress=say,
                    on_saved=_on_saved,
                    on_queue_state=lambda state: job.progress(phase=state))
            job.push({"type": "line", "outcome": True, "text": message})
            if ok:
                job.result = out_path.name
                if any(held.is_held(p) for p in final):
                    gallery.push_held(job)
            job.mark_outcome("done" if ok else "failed")
        return ok
    return media_handover_job(_upscale)


@_router.post("/api/imagine/file/{name}/upscale",
              dependencies=[Depends(gallery.require_owner("image"))])
async def imagine_upscale(name: str, req: UpscaleRequest, request: Request):
    """Upscale a generated image with a registered ESRGAN model; the result is
    a new gallery image. Returns ``{"job_id"}``."""
    source = _image_path(name)
    try:
        upscaler = validate_upscaler(req.upscaler)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(503, "Upscaling needs this server's background job "
                                 "registry, which is unavailable.")
    self_url = resolve_self_url(request.app)
    if not self_url:
        raise HTTPException(503, "Upscaling needs this server's own address to free "
                                 "VRAM first, and it could not be determined.")
    extra_meta = {k: v for k, v in gallery.read_sidecar("image", source).items()
                  if k not in _UPSCALE_DROPPED_META}
    name_out = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}.png"
    owner = principal_id(request)
    job = jobs.start_fn(
        "imagine",
        carry_request_privacy(_make_upscale(
            source=source, upscaler=upscaler, name=name_out,
            keeps=media_keep_check(request), owner=owner, self_url=self_url,
            instance_token=getattr(request.app.state, "instance_token", None),
            extra_meta=extra_meta)),
        result_path=name_out, owner=owner)
    return {"job_id": job.id}


@_router.get("/api/imagine/history")
async def imagine_history(request: Request):
    """Generated images, newest first, with their sidecar metadata, and under
    ``held`` the images held only while localm runs - filtered to
    the caller's own (an admin/owner sees all; unowned/legacy entries stay
    visible to everyone, matching gallery.require_owner)."""
    images_dir = _images_dir()
    show_path = path_formatter(request)
    items = []
    if images_dir.is_dir():
        for p in sorted(images_dir.glob("*.png"),
                        key=lambda f: f.stat().st_mtime, reverse=True)[:100]:
            meta = gallery.read_sidecar("image", p)
            items.append({"name": p.name, "meta": map_strings(meta, show_path),
                          "path": show_path(p),
                          "mtime": p.stat().st_mtime})
    allowed = set(gallery.owned_names(request, "image", [it["name"] for it in items]))
    return {"images": [it for it in items if it["name"] in allowed],
            "held": gallery.held_items(request, "image", show_path)}


@_router.get("/api/imagine/comfy-models")
async def imagine_comfy_models(request: Request):
    """Model-file slots the active image workflow exposes (for the Workflow
    panel's model-picker dropdowns), plus the LoRA files ComfyUI currently has
    installed (for the generation form's LoRA picker), resolved against the
    live ComfyUI. Reports unreachability rather than returning a
    silently-empty picker.

    LoRAs are enumerated separately from ``slots``: a LoraLoader node is not
    normally present in the active workflow JSON (the plugin injects one at
    generation time only when a LoRA is requested - see comfy.py's
    ``_build_image_workflow``), so the ``workflow_model_slots`` node walk that
    builds ``slots`` would never surface it.

    Each slot also carries the localm ``model_type`` its loader node holds, the
    declared role it fills (``role_id``/``role_label`` from
    ``host.register_model_role``), and ``installed`` - decided by the SAME rule
    preflight uses to call a model missing, so the picker cannot call a slot fine
    that generation then refuses. ``roles`` reports every declared role including
    ones this workflow has no slot for, and ``registry_models`` lists this box's
    own registered component models by type. Both are answered from the registry,
    so they are returned even when ComfyUI is unreachable: "we could not ask
    ComfyUI" is a different answer from "you have nothing".

    The slot/LoRA resolution is a blocking urlopen of ComfyUI's /object_info
    (commonly several MB, 10s timeout), so it runs OFF the event loop, the same
    way the /comfy-launch route below offloads its own slow call.

    Bounded at a bit over comfy_object_info's own 10s urlopen timeout, so this
    only fires for a call genuinely stuck beyond that (a wedged native call, not
    an ordinary slow-ComfyUI load). That one budget also covers the registry
    read the role join needs, a small local JSON, and that read sits inside the
    SAME offload so it cannot land back on the event loop. settings() gets its
    own offload below: it can reach sanitize_comfy_url's blocking DNS lookup, a
    second way onto the event loop distinct from the /object_info fetch."""
    from localm.config import load_config
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.plugins.media_roles import plugin_model_roles
    # Read in the request, not in the worker: this walks the plugin manager's
    # in-memory descriptors and does no I/O.
    roles = plugin_model_roles(request.app, "image")
    try:
        s = await run_in_threadpool_bounded(_backend.settings, load_config(), timeout=20.0)
        resolved = await run_in_threadpool_bounded(
            _backend._comfy_model_roles, s, roles, timeout=20.0)
        loras = await run_in_threadpool_bounded(_backend._comfy_lora_options, s, timeout=20.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Reading ComfyUI's model list timed out: {e}") from e
    out = {"loras": loras or [], **resolved}
    if _host is not None and _host.caller_is_owner(request):
        out["api_url"] = s["api_url"]
    if not resolved["reachable"]:
        out["message"] = ("ComfyUI is not running or does not answer - "
                          "launch it to see available models.")
    return out


@_router.post("/api/imagine/comfy-launch")
async def imagine_comfy_launch(request: Request):
    """Start (or confirm) ComfyUI is up for the image plugin, without running a
    generation - backs the Workflow panel's "Launch ComfyUI" button. Runs the
    same ensure_available() path a real generation uses, off the event loop
    since a cold ComfyUI start can take minutes. settings() itself is also
    offloaded (a separate, short budget): it can reach sanitize_comfy_url's
    blocking DNS lookup.

    Bounded at the SAME comfy_launch_timeout ensure_comfy itself will honour
    (comfy_launch_wait_seconds), plus a buffer, never an independent value: a
    smaller bound would abort a launch still progressing under a larger
    user-configured timeout."""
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
    host.mount_router(make_inputs_router("image", "imagine", _backend, host))
    host.mount_router(_router)
    # Workflow management (list/upload/select/delete) for the Image page, scoped
    # to this plugin's capability.
    from localm.media_workflows import make_workflow_router, migrate_legacy_override
    host.mount_router(make_workflow_router("image"))
    from localm.media.native_models import make_router as make_native_models_router
    host.mount_router(make_native_models_router("image", "imagine", _backend))
    from localm.media.native_workflows import make_router as make_native_workflow_router
    host.mount_router(make_native_workflow_router("image"))
    # One-time: rescue any legacy personal override left INSIDE the package
    # (localm/image_gen/flux_workflow.json) into home/workflows, which survives a
    # self-update (the localm/ dir is whole-tree-replaced). No-op when absent.
    migrate_legacy_override("image")

    # Register model roles
    from localm.plugins.contract import ModelRoleDescriptor
    host.register_model_role(ModelRoleDescriptor("image-unet", "Diffusion model (UNet)", "diffusion-unet"))
    host.register_model_role(ModelRoleDescriptor("image-clip1", "Text encoder 1 (CLIP-L)", "text-encoder", required=False))
    host.register_model_role(ModelRoleDescriptor("image-clip2", "Text encoder 2 (T5/CLIP-G)", "text-encoder", required=False))
    host.register_model_role(ModelRoleDescriptor("image-vae", "VAE", "vae", required=False))
    host.register_model_role(ModelRoleDescriptor("image-lora", "LoRA", "lora", required=False))

    # "On app start" readiness check: fire-and-forget, does not block plugin
    # registration and does not attempt to launch ComfyUI.
    from localm.media.comfy_client import warm_comfy_status_async
    warm_comfy_status_async()


def unregister() -> None:
    pass
