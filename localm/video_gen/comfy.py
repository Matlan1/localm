# SPDX-License-Identifier: AGPL-3.0-or-later
"""
ComfyUI Wan 2.2 short-video generation.

Mirrors localm.music_gen.comfy: standalone module, reachable from the GUI,
the CLI, or any other caller.  Uses the same ComfyUI server as image and
music generation - the model files for the committed template (the public
Wan 2.2 TI2V 5B stack, ComfyUI v0.3.46+) live in ComfyUI's model dirs:

    models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors
    models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
    models/vae/wan2.2_vae.safetensors

Unlike ACE-Step audio, video length is NOT arbitrary: the model attends over
all frames at once, so VRAM and time grow with the frame count and quality
degrades well past the native ~5 s.  Wan requires 4k+1 frames; the requested
duration is snapped to the nearest valid count (121 frames = 5 s at 24 fps).

The same prompt is text-to-video by default; pass *input_image* to animate an
existing picture (image-to-video) instead.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Optional

# urllib.request is no longer used directly here (the transport moved to
# localm.media.comfy_client), but tests patch it as a module attribute -
# patch.object(comfy.urllib.request, "urlopen", ...) - and resolving
# comfy.urllib.request needs the name bound in this namespace. The shared client
# calls the SAME (global) module object, so the patch still bites.
import urllib.request  # noqa: F401

# Shared ComfyUI plumbing lives in localm.media.comfy_client - one server, one
# set of helpers. Imported as bare module globals so a test patching
# localm.video_gen.comfy.<name> still rebinds what generate_video calls.
from localm.media.comfy_client import (
    _localm_unload,
    _upload_image,
    _with_warning,
    submit_unreachable,
    apply_model_overrides,
    comfy_console_tail_start,
    comfy_console_warnings_since,
    launch_log_hint,
    comfy_exec_error_message,
    comfy_fetch_output,
    comfy_http_error_detail,
    comfy_poll_until_done,
    comfy_runs_on_amd,
    comfy_wait_heartbeat,
    comfy_submit_prompt,
    apply_weight_dtype,
    contain_comfy_artifacts,
    default_api_url,
    ensure_comfy,
    inject_device_placement,
    POLL_CANCELLED,
    POLL_EXEC_ERROR,
    POLL_TIMEOUT,
    preflight_models,
    select_output_info,
    set_video_fps,
    unfetched_outputs_note,
    set_seed_on_all,
    SUBMIT_ERROR,
    SUBMIT_HTTP_ERROR,
    SUBMIT_NO_ID,
    SUBMIT_URL_ERROR,
    UploadedInputCopy,
    upload_input,
)
from localm.media import comfy_client as _comfy_client
from localm.media import comfy_inputs as ci

# wan_workflow.json is the committed generic template (public Wan 2.2 5B
# stack).  Drop a wan_workflow_local.json next to it (gitignored) to use
# your own checkpoint/graph without publishing which models you run.  The
# parameters are injected by ROLE (the sampler is found by class_type and the
# positive / negative / latent / CreateVideo nodes by following its graph
# edges), so a local graph does not have to preserve any particular node ids -
# it only has to wire a KSampler with positive/negative/latent_image inputs.
_WORKFLOW_PATH = Path(__file__).parent / "wan_workflow.json"
_WORKFLOW_LOCAL_PATH = Path(__file__).parent / "wan_workflow_local.json"


def workflow_path() -> Path:
    # 1. a workflow the user selected for the video plugin, 2. the legacy
    # wan_workflow_local.json, 3. the committed template. Selection is additive.
    try:
        from localm.media_workflows import active_workflow_path
        selected = active_workflow_path("video")
        if selected is not None:
            return selected
    except Exception:
        pass
    return _WORKFLOW_LOCAL_PATH if _WORKFLOW_LOCAL_PATH.is_file() else _WORKFLOW_PATH


def _snap_frames(seconds: float, fps: float) -> int:
    """Wan generates 4k+1 frames; snap the requested duration to the
    nearest valid count (minimum 5 frames)."""
    frames = round(seconds * fps)
    return max(5, 4 * round((frames - 1) / 4) + 1)


# The frame rate for a workflow without one.
DEFAULT_FPS = 24

# Spatial tile side and overlap, in output pixels, of the VAE decode on an AMD GPU.
AMD_VAE_DECODE_TILE_PX = 192
AMD_VAE_DECODE_OVERLAP_PX = 48


def tile_vae_decode(workflow: dict, frames: int, *, tile_px: int = AMD_VAE_DECODE_TILE_PX,
                    overlap_px: int = AMD_VAE_DECODE_OVERLAP_PX) -> int:
    """Turn every plain ``VAEDecode`` node of *workflow* into a ``VAEDecodeTiled``
    node, in place, under the same node id with the same ``samples`` and ``vae``
    inputs: spatial tiles of *tile_px* with *overlap_px* overlap, and one temporal
    tile spanning all *frames*. Returns the number of nodes changed."""
    temporal = max(8, -(-int(frames) // 4) * 4)
    changed = 0
    for node in workflow.values():
        if not isinstance(node, dict) or node.get("class_type") != "VAEDecode":
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            inputs = {}
        node["class_type"] = "VAEDecodeTiled"
        node["inputs"] = {
            "samples": inputs.get("samples"),
            "vae": inputs.get("vae"),
            "tile_size": int(tile_px),
            "overlap": int(overlap_px),
            "temporal_size": temporal,
            "temporal_overlap": 8,
        }
        changed += 1
    return changed


# Output keys that ComfyUI save nodes use in /history, by node family:
# SaveVideo/SaveWEBM report under "images" (with an animated flag),
# VHS_VideoCombine under "gifs"; newer builds may use "videos".
_OUTPUT_KEYS = ("videos", "gifs", "images")


def _build_video_workflow(
    workflow: dict,
    *,
    prompt: str,
    negative_prompt: Optional[str],
    frames: int,
    fps: Optional[float],
    width: Optional[int],
    height: Optional[int],
    steps: Optional[int],
    cfg: Optional[float],
    seed: int,
    float_type: Optional[str],
    files: Optional[dict] = None,
    info: Optional[dict] = None,
    workflow_inputs: Optional[dict] = None,
    owner: bool = True,
    check_only: bool = False,
    loras: Optional[list] = None,
) -> tuple[bool, str, Optional[ci.PreparedInputs]]:
    """Shape the Wan workflow in place from the call's parameters. Uploads nothing.

    Returns ``(ok, message, prepared)``. ``ok=False`` with a message
    when the graph has no sampler or latent node localm can drive, a file in
    *files* is missing, a key of *files* or a value of *workflow_inputs* is
    refused, or a media loader the run needs has no file. ``prepared`` holds where
    each file of *files* goes once uploaded and the notes the caller shows; it is
    None when ``ok`` is False.

    The prompt and negative prompt go to the text nodes traced back from the
    first sampler through conditioning nodes; steps and cfg to every sampler of
    the chain (with a two-stage split rescaled); the frame count and size to the
    first sampler's latent source; *fps*, when given, to the video save nodes. *loras* (``[{"name", "file", "strength",
    "stage"}]``) each get a LoRA loader after the diffusion model loader of their
    stage (:func:`localm.media.comfy_inputs.insert_loras`). *workflow_inputs* go first, so the call's own
    values win where both set an input (each such field is a note). *check_only* shapes the
    graph for a model check: files and workflow fields are neither bound nor
    refused."""
    warnings: list = []
    chain = ci.sampler_chain(workflow, info)
    head = workflow.get(chain[0]) if chain else None
    latent_id = ci.link_source_id(head, "latent_image") if head else None
    latent = workflow.get(latent_id) if latent_id is not None else None
    if head is None or not isinstance(latent, dict) or not isinstance(latent.get("inputs"), dict):
        return False, (
            "The video workflow has no sampler / latent node (with inputs) "
            "localm can drive. Export a Wan 2.2 workflow from ComfyUI (Save -> API "
            "format) and select it on the Workflow panel of the Video page."), None
    for path in (files or {}).values():
        if not Path(path).is_file():
            return False, f"Input file not found: {path}", None

    written: dict = {}
    if not check_only:
        try:
            ci.apply_workflow_inputs(workflow, workflow_inputs, info, owner=owner, media="video")
        except ci.WorkflowInputError as e:
            return False, str(e), None
        written = ci.workflow_field_values(workflow, workflow_inputs)

    pos, neg = ci.sampler_text_nodes(workflow, chain[0], info)
    if not ci.write_prompt(workflow, pos, prompt, info):
        warnings.append(ci.NO_PROMPT_WARNING)
    if negative_prompt is not None and not ci.write_prompt(workflow, neg, negative_prompt, info):
        warnings.append(ci.NO_NEGATIVE_WARNING)
    for ids, which in ((pos, "prompt"), (neg if negative_prompt is not None else [], "negative prompt")):
        note = ci.prompt_spread_note(workflow, ids, info, which)
        if note:
            warnings.append(note)
    latent_inputs = latent["inputs"]
    latent_title = ci.node_title(workflow, str(latent_id))
    for name, value, option in (("length", frames, "frame count"), ("width", width, "width"),
                                ("height", height, "height")):
        if value is None:
            continue
        if name in latent_inputs and not ci.is_link(latent_inputs[name]):
            latent_inputs[name] = value
        else:
            warnings.append(f"The latent node \"{latent_title}\" takes no {name} localm can "
                            f"set, so the {option} ({value}) was not used.")
    set_seed_on_all(workflow, seed)
    if steps is not None:
        ci.set_chain_steps(workflow, chain, steps)
        for sid in ci.empty_stages(workflow, chain):
            warnings.append(f"With {steps} steps the stage \"{ci.node_title(workflow, sid)}\" "
                            "of this workflow runs no step; give more steps to use every stage.")
    if cfg is not None:
        ci.set_chain_value(workflow, chain, "cfg", cfg)
    if fps is not None:
        set_video_fps(workflow, fps)
    dtype_note = apply_weight_dtype(workflow, float_type)
    if dtype_note:
        warnings.append(dtype_note)
    if loras:
        try:
            ci.insert_loras(workflow, chain, loras, info)
        except ci.WorkflowInputError as e:
            return False, str(e), None
    if check_only:
        return True, "", ci.PreparedInputs([], warnings)
    warnings.extend(ci.overridden_fields(workflow, written))
    try:
        bindings = ci.bind_media_inputs(workflow, files or {}, info)
    except ci.MediaInputError as e:
        return False, str(e), None
    return True, "", ci.PreparedInputs(bindings, warnings,
                                      ci.sent_fields(workflow, workflow_inputs))


def _registered_lora_files(loras: Optional[list]) -> tuple[list, Optional[str]]:
    """``([{"name", "file", "strength", "stage"}], None)`` for the registered LoRAs
    *loras* (``[{"name", "strength", "stage"?}]``), ``file`` being the LoRA's file
    name, or ``([], reason)`` when one is not a registered LoRA file."""
    if not loras:
        return [], None
    from localm.config import load_registry
    reg = load_registry()
    out = []
    for item in loras:
        name = str(item.get("name") or "").strip()
        entry = reg.get(name)
        raw = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(entry, dict) or entry.get("model_type") != "lora" or not raw:
            return [], f"'{name}' is not a registered LoRA."
        out.append({"name": name, "file": Path(str(raw)).name,
                    "strength": float(item.get("strength", 1.0)),
                    "stage": item.get("stage") or "both"})
    return out, None


def _upload_media(path, api_url: str, kind: str) -> str:
    """Upload one input file of *kind* to ComfyUI and return its ComfyUI name."""
    if kind == "image":
        return _upload_image(Path(path), api_url)
    return upload_input(Path(path), api_url, kind)


def _write_video_sidecar(
    output_path: Path,
    *,
    prompt: str,
    negative_prompt: Optional[str],
    frames: int,
    fps: float,
    seconds: float,
    width: Optional[int],
    height: Optional[int],
    seed: int,
    steps: Optional[int],
    cfg: Optional[float],
    input_image: Optional[Path],
    start_time: float,
    record: Optional[dict] = None,
    comfy_console_warning: Optional[str] = None,
    comfy_console_checked: bool = False,
) -> Optional[str]:
    """Write the ``<output>.json`` reproducibility sidecar next to the clip.

    The clip is already saved; a failed sidecar must not fail the whole
    generation - returns a note string on failure (surfaced, not swallowed),
    else None.

    ``comfy_console_warning``/``comfy_console_checked`` mirror
    image_gen.comfy._write_image_sidecar's fields: ComfyUI can silently
    under-apply a mismatched checkpoint's weights and still report success, and
    the pair keeps "checked, found nothing" distinct from "could not check at
    all" (a remote or already-running ComfyUI localm did not launch)."""
    try:
        sidecar = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seconds": round(seconds, 2),
            "frames": frames,
            "fps": fps,
            "width": width,
            "height": height,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "comfy_console_warning": comfy_console_warning,
            "comfy_console_checked": comfy_console_checked,
            "input_image": str(input_image) if input_image else None,
            **(record or {}),
            "elapsed_seconds": round(time.time() - start_time, 1),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        output_path.with_suffix(output_path.suffix + ".json").write_text(
            json.dumps({k: v for k, v in sidecar.items() if v is not None},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as e:
        # The clip is already saved; a failed sidecar must not fail the whole
        # generation - surface it as a note instead of silently swallowing it.
        return (
            f"the reproducibility sidecar could not be saved ({e}); "
            "the clip itself was saved."
        )
    return None


def generate_video(
    prompt: str,
    output_path: Path,
    *,
    negative_prompt: Optional[str] = None,
    seconds: float = 5.0,
    fps: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    seed: Optional[int] = None,
    input_image: Optional[Path] = None,
    end_image: Optional[Path] = None,
    images: Optional[dict] = None,
    workflow_inputs: Optional[dict] = None,
    owner: bool = True,
    loras: Optional[list] = None,
    model_overrides: Optional[dict] = None,
    api_url: Optional[str] = None,
    localm_url: Optional[str] = None,
    instance_token: Optional[str] = None,
    max_poll_seconds: int = 3600,
    on_progress=None,
    write_sidecar: bool = True,
    launch_cmd: Optional[str] = None,
    workdir: Optional[str] = None,
    float_type: Optional[str] = None,
    swap: bool = True,
    cancel_check: Optional[callable] = None,
    delete_outputs: bool = False,
    containment_required: bool = False,
    placement: Optional[dict] = None,
) -> tuple[bool, str]:
    """
    Generate a short video clip and save it to *output_path* (MP4).

    Parameters
    ----------
    prompt
        Scene description - subject, motion, camera, lighting.  Motion verbs
        matter; a static description tends to produce a static clip.
    output_path
        Destination file (.mp4).  Parent directories are created if needed.
    negative_prompt
        Things to steer away from.  None keeps the template's default
        (blur/distortion/watermark suppression).
    seconds
        Clip length.  Snapped to Wan's 4k+1 frame rule.  ~5 s is the native
        sweet spot; longer single-pass clips cost VRAM and time linearly and
        degrade in coherence.
    fps
        Output frame rate. None keeps the workflow's own (:func:`comfy_client.video_rates`),
        or writes ``DEFAULT_FPS`` where it has none that can be read. Frames that a node of
        the workflow adds between the sampled ones are not sampled.
    width / height
        Output resolution.  None keeps the template default (1280x704 -
        the model's NATIVE resolution; Wan 2.2 5B was trained at 720p and
        output collapses into washed-out smears well below it, so iterate
        by shortening the clip, not by shrinking the frame).  Must be
        multiples of 16.
    steps / cfg
        Sampler settings.  None keeps the template defaults (30 / 5.0).
    seed
        Noise seed for reproducible output.  Randomised if not given.
    input_image
        Animate this picture instead of starting from noise (image-to-video).
        The image is uploaded to ComfyUI and fed as the latent's start frame.
    end_image
        Optional last frame; goes to the workflow's end image input.
    images
        ``{key: path}`` more input files: the key is a loader's node id, its
        title or a role (``start_image``, ``end_image``). *input_image* and
        *end_image* are the ``start_image`` and ``end_image`` keys.
    workflow_inputs
        ``{node_id: {input_name: value}}`` values for the workflow's own fields,
        checked against ComfyUI's node list
        (:func:`localm.media.comfy_inputs.apply_workflow_inputs`).
    owner
        Whether the caller may set single-line text fields.
    loras
        ``[{"name", "strength", "stage"}]`` registered LoRAs; each goes into a LoRA
        loader after the diffusion model of its ``stage`` (``both``, ``high`` or
        ``low``, default ``both``); ComfyUI must list its file.
    model_overrides
        Generic per-node model-slot overrides (see image_gen.comfy.generate_image's
        docstring for the full explanation) - ``{node_id: {input_name: value}}``,
        applied before any other workflow shaping.
    api_url
        ComfyUI base URL; defaults to the shared resolution
        (FLUX_API_URL env var, else http://127.0.0.1:8188).
    localm_url
        localm server /v1 URL to unload before generation (VRAM handoff).
    instance_token
        This server's own attach token, forwarded to the ``localm_url``
        unload call so it authenticates on a keyless (open-mode) server too -
        see ``selfclient.self_request``'s docstring. Only used as a fallback
        when no owner API key is configured.
    max_poll_seconds
        Timeout waiting for ComfyUI (default 60 minutes - video is slow,
        especially without flash attention).
    on_progress
        Optional ``Callable[[str], None]`` for status lines.
    write_sidecar
        Write a ``<output>.json`` sidecar with the prompt and settings so
        the clip can be reproduced.  Pass False in privacy mode. The clip's
        own container metadata is stripped either way, so the sidecar is the
        only file on disk that records the prompt.
    delete_outputs
        Remove ComfyUI's copies: its history entry and its output file after a
        fetch, and the uploaded *input_image* on every way out once it is uploaded
        (see ``UploadedInputCopy``). A copy that stays is named in the message.
    containment_required
        With *delete_outputs*, a ComfyUI copy or history entry that could not
        be removed fails the generation: ``(False, "Output withheld: ...")``.

    Returns
    -------
    (ok, message)
    """
    def _say(text: str) -> None:
        if on_progress:
            try:
                on_progress(text)
            except Exception:
                pass

    api_url = (api_url or default_api_url()).rstrip("/")
    if seconds <= 0:
        return False, "Duration must be positive."
    if fps is not None and fps <= 0:
        return False, "FPS must be positive."

    files = dict(images or {})
    for key, path in (("start_image", input_image), ("end_image", end_image)):
        if path is not None:
            if key in files:
                return False, f"Two files were given for \"{key}\"."
            files[key] = path
    lora_files, refused = _registered_lora_files(loras)
    if refused:
        return False, refused

    # Make sure ComfyUI is up (auto-launching when configured) - before
    # costing the user an LLM unload
    ok, msg = ensure_comfy(api_url, on_progress=_say,
                           launch_cmd=launch_cmd, workdir=workdir)
    if not ok:
        return False, msg

    # The LLM unload (the expensive VRAM handoff) is deferred to AFTER the workflow
    # is built and the model preflight passes, so a missing model file fails before
    # it costs the user a pointless unload + reload.

    try:
        workflow = json.loads(workflow_path().read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"Failed to load Wan workflow template: {e}"
    if model_overrides:
        apply_model_overrides(workflow, model_overrides)

    seed = seed if seed is not None else random.randint(1, 10 ** 12)
    own_fps, factor = _comfy_client.video_rates(workflow, workflow_inputs)
    write_fps = fps or (None if own_fps else DEFAULT_FPS)
    fps = fps or own_fps or DEFAULT_FPS
    sampled_fps = fps / factor
    frames = _snap_frames(seconds, sampled_fps)

    info = _comfy_client.comfy_object_info(api_url)
    ok, msg, prepared = _build_video_workflow(
        workflow,
        prompt=prompt,
        negative_prompt=negative_prompt,
        frames=frames,
        fps=write_fps,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        float_type=float_type,
        files=files,
        info=info,
        workflow_inputs=workflow_inputs,
        owner=owner,
        loras=lora_files,
    )
    if not ok:
        return False, msg
    warnings = prepared.warnings if prepared is not None else []
    for note in warnings:
        _say(note)

    input_copy = UploadedInputCopy(None, api_url, delete_outputs=delete_outputs,
                                   comfy_workdir=workdir)

    def _run_job() -> tuple[bool, str]:
        # Decode in spatial tiles on an AMD GPU. See test_shipped_workflow_decode_is_tiled_on_amd.
        if comfy_runs_on_amd(api_url) and tile_vae_decode(workflow, frames):
            _say(f"Decoding in {AMD_VAE_DECODE_TILE_PX} px tiles to keep each GPU step short "
                 "on this AMD GPU.")

        # Pre-submit model validation: confirm the Wan model files exist (substituting
        # an unambiguous precision variant), failing EARLY with the exact missing file
        # BEFORE the LLM unload. Best-effort when /object_info is unreachable.
        pf_ok, pf_msg = preflight_models(workflow, api_url, on_progress=_say, info=info)
        if not pf_ok:
            return False, pf_msg

        up_ok, up_msg = ci.upload_bindings(
            workflow, prepared, lambda path, kind: _upload_media(path, api_url, kind),
            input_copy.add)
        if not up_ok:
            return False, up_msg

        # Now free VRAM (the workflow is valid). swap=False keeps the chat model hot.
        if swap:
            _localm_unload(localm_url, instance_token, on_failure=_say, label="video")

        # Per-component GPU placement (opt-in, multi-GPU only): inject the core Select*Device
        # nodes per the plan resolve_media_placement() decided. A component whose loader is
        # absent from this graph is surfaced to the user, never silently dropped; the
        # happy-path summary already went out via the placement notice.
        if placement:
            for _note in inject_device_placement(workflow, placement):
                if "could not place" in _note:
                    _say(_note)

        # Queue. Mark 'now' in ComfyUI's own console log FIRST (comfy_console_tail_start),
        # so any silent partial-apply warning it prints while running THIS prompt (a
        # mismatched checkpoint's UNet/CLIP/VAE keys, ...) can be attributed to this
        # generation and not an earlier one. None when localm did not launch this
        # ComfyUI itself; comfy_console_warnings_since() then always reports
        # checked=False.
        console_tail_start = comfy_console_tail_start(api_url)
        kind, value = comfy_submit_prompt(api_url, workflow)
        if kind == SUBMIT_NO_ID:
            return False, (
                "ComfyUI accepted the request but returned no prompt_id.\n"
                "Check the ComfyUI console for workflow validation errors: a node "
                "this ComfyUI lacks (the Wan nodes need ComfyUI v0.3.46+) or a value "
                "it refuses."
            )
        elif kind == SUBMIT_HTTP_ERROR:
            return False, (
                f"ComfyUI rejected the Wan 2.2 workflow (HTTP {value.code}):\n"
                f"{comfy_http_error_detail(value)}\n"
                "This ComfyUI may lack a node the workflow uses (the Wan nodes need "
                "ComfyUI v0.3.46+)."
            )
        elif kind == SUBMIT_URL_ERROR:
            return False, submit_unreachable(f"Could not connect to ComfyUI at {api_url}: {value}")
        elif kind == SUBMIT_ERROR:
            return False, f"Error queuing prompt in ComfyUI: {value}"
        prompt_id = value
        input_copy.prompt_id = str(prompt_id)

        _say(f"Rendering {frames} frames ({frames / sampled_fps:.1f}s at {fps:g} fps)…")

        # Poll history until the clip is rendered, reporting the ComfyUI queue
        # position while queued and the elapsed rendering time every 15s. start_time
        # is taken here so the sidecar's elapsed_seconds covers poll + download.
        start_time = time.time()
        _tick = comfy_wait_heartbeat(api_url, prompt_id, _say) if on_progress else None

        status, payload = comfy_poll_until_done(
            api_url, prompt_id,
            max_poll_seconds=max_poll_seconds,
            cancel_check=cancel_check,
            on_tick=_tick,
        )
        if status == POLL_CANCELLED:
            return False, "Generation cancelled."
        if status == POLL_EXEC_ERROR:
            return False, comfy_exec_error_message(payload, api_url)
        if status == POLL_TIMEOUT:
            msg = (
                f"Video generation timed out after {max_poll_seconds // 60} minutes."
            )
            if payload is not None:
                # A persistent poll error means ComfyUI likely crashed or went
                # unreachable, not just a slow render - say so instead of hiding it.
                msg += f" Last poll error: {payload}"
            return False, msg

        # status == POLL_FINISHED means ComfyUI reported no execution_error - but a
        # node whose weights only partly matched (a mismatched checkpoint's UNet/CLIP
        # keys, ...) is not an execution_error to ComfyUI, only a console warning, and
        # the run still "succeeds" with that component silently under-applied. Check
        # for any KNOWN warning of that shape printed while THIS prompt ran (see
        # NEW-COMFY-SILENT-PARTIAL-APPLY in image_gen/comfy.py). console_checked
        # reflects whether a real read actually happened just now, not whether
        # console_tail_start found a process before the prompt was even submitted.
        console_checked, comfy_console_warnings = comfy_console_warnings_since(
            api_url, console_tail_start)
        comfy_console_warning_text = ("; ".join(comfy_console_warnings)
                                      if comfy_console_warnings else None)
        comfy_console_msg = (
            "WARNING: ComfyUI's own console reported: "
            + comfy_console_warning_text
            + ". The generation still completed, but the requested model weights "
              "may not have fully applied" + launch_log_hint(api_url) + "."
        ) if comfy_console_warning_text else ""

        video_info = select_output_info(payload, _OUTPUT_KEYS)

        if not video_info:
            return False, (
                "Generation finished but no video output was found in ComfyUI "
                "history. Check the ComfyUI console - a SaveVideo node error or "
                "an outdated ComfyUI (need v0.3.46+ for Wan 2.2) is likely."
            )

        # Fetch the file from ComfyUI and save locally
        try:
            output_sha256 = comfy_fetch_output(api_url, video_info, output_path, timeout=120)
        except Exception as e:
            return False, f"Failed to download generated clip from ComfyUI: {e}"

        # Output containment: when delete_outputs is set (opt-in, forced True by
        # the caller in privacy mode), clear ComfyUI's history entry (the
        # Queue/History + gallery view) and delete ComfyUI's own on-disk copy of
        # the clip. Returns a warning when the file copy could not be removed
        # (e.g. comfy_output_dir unset). With delete_outputs off it does nothing.
        contain_warning = contain_comfy_artifacts(
            api_url, prompt_id,
            {"filename": video_info.get("filename"),
             "subfolder": video_info.get("subfolder", ""),
             "type": video_info.get("type", "output")},
            comfy_workdir=workdir,
            output_sha256=output_sha256,
            delete_outputs=delete_outputs,
        )
        if containment_required and contain_warning:
            return False, f"Output withheld: {contain_warning}"

        # Sidecar JSON - everything needed to reproduce or tweak the clip.
        # Skipped entirely in privacy mode (write_sidecar=False): with the container
        # metadata stripped by the backend facade, the sidecar is the only file that records the
        # prompt. The console warning (a real quality issue with THIS clip) is still
        # reported in the message either way - only the sidecar's record of it is
        # what privacy mode suppresses.
        output_warning = "\n".join(w for w in (
            contain_warning,
            unfetched_outputs_note(payload, _OUTPUT_KEYS, video_info)) if w)
        if not write_sidecar:
            return True, _with_warning(
                _with_warning(
                    f"Clip saved to {output_path} "
                    f"(seed {seed} - reuse it to reproduce)", output_warning),
                comfy_console_msg)

        sidecar_warning = _write_video_sidecar(
            output_path,
            prompt=prompt,
            negative_prompt=negative_prompt,
            frames=frames,
            fps=fps,
            seconds=frames / sampled_fps,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            cfg=cfg,
            input_image=input_image,
            record={**(prepared.record() if prepared is not None else {}),
                    **({"loras": [{k: x[k] for k in ("name", "strength", "stage")}
                                  for x in lora_files]} if lora_files else {})},
            start_time=start_time,
            comfy_console_warning=comfy_console_warning_text,
            comfy_console_checked=console_checked,
        )

        return True, _with_warning(
            _with_warning(
                _with_warning(
                    f"Clip saved to {output_path} "
                    f"(seed {seed} - reuse it to reproduce)", output_warning),
                comfy_console_msg),
            sidecar_warning)

    ok, message = input_copy.run(_run_job)
    if ok and warnings:
        message = _with_warning(message, "\n".join(warnings))
    return ok, message
