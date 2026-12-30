# SPDX-License-Identifier: AGPL-3.0-or-later
"""
ComfyUI FLUX image generation.

Standalone module - usable from the localcoder agent tool, the CLI,
or any other caller.  No coder-plugin dependencies.

The generic ComfyUI plumbing (role resolution, model preflight, the VRAM
handoff, server launch, the queue / poll / download transport, output
containment) lives in ``localm.media.comfy_client`` and is shared with the
video and music generators. This module keeps only the FLUX-specific workflow
shaping. The shared helpers are re-imported into this module's namespace and
called as bare globals so monkeypatching ``localm.image_gen.comfy.<name>``
still takes effect.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Optional

# Bound in this namespace so localm.image_gen.comfy.os and
# localm.image_gen.comfy.urllib.request resolve; the shared client in
# localm.media.comfy_client calls the SAME module objects.
import os  # noqa: F401
import urllib.request  # noqa: F401

# Shared ComfyUI plumbing. Imported as bare module globals (not via the package)
# so a test patching localm.image_gen.comfy.<name> still rebinds what
# generate_image / apply_fast_dequant call.
from localm.media.comfy_client import (
    _amd_rocm_launch_env,
    _combo_options,
    _comfy_alive,
    _comfy_output_root,
    _derive_workdir_from_cmd,
    _format_missing,
    _image_dimensions,
    _is_link,
    _link_source_id,
    _localm_unload,
    _looks_like_model_files,
    _normalize_model_base,
    _pick_variant,
    _upload_image,
    _venv_python,
    _with_warning,
    submit_unreachable,
    apply_model_overrides,
    clear_comfy_history,
    comfy_console_tail_start,
    comfy_console_warnings_since,
    launch_log_hint,
    comfy_exec_error_message,
    comfy_fetch_output,
    comfy_http_error_detail,
    comfy_object_info,
    comfy_poll_until_done,
    comfy_wait_heartbeat,
    comfy_submit_prompt,
    contain_comfy_artifacts,
    default_api_url,
    discover_launch_cmd,
    ensure_comfy,
    find_node_by_class,
    find_component_producer,
    find_component_producers,
    select_output_info,
    unfetched_outputs_note,
    upload_input,
    find_nodes_by_class,
    free_comfy_vram,
    history_execution_error,
    inject_device_placement,
    interrupt_comfy,
    next_node_id,
    POLL_CANCELLED,
    POLL_EXEC_ERROR,
    POLL_FINISHED,
    POLL_TIMEOUT,
    preflight_models,
    resolve_sampler_roles,
    sanitize_comfy_url,
    sanitize_comfy_url_checked,
    set_seed_on,
    set_seed_on_all,
    SUBMIT_ERROR,
    SUBMIT_HTTP_ERROR,
    SUBMIT_NO_ID,
    SUBMIT_OK,
    SUBMIT_URL_ERROR,
    UploadedInputCopy,
    workflow_model_slots,
)
from localm.media import comfy_client as _comfy_client
from localm.media import comfy_inputs as ci

# load_config is referenced by some tests as a module attribute (a soft,
# raising=False patch); the real resolution still happens via localm.config
# inside ensure_comfy. Re-export it here so that attribute exists.
from localm.config import load_config  # noqa: F401

# Re-export the shared ComfyUI helpers as part of this module's surface, so they
# are reachable and patchable as localm.image_gen.comfy.<name>.
__all__ = [
    "generate_image", "apply_fast_dequant", "is_safe_lora_name",
    "_amd_rocm_launch_env", "_combo_options", "_comfy_alive",
    "_comfy_output_root", "_derive_workdir_from_cmd", "_format_missing",
    "_image_dimensions", "_is_link", "_link_source_id", "_localm_unload",
    "_looks_like_model_files", "_normalize_model_base", "_pick_variant",
    "_upload_image", "_venv_python", "_with_warning",
    "apply_model_overrides", "clear_comfy_history",
    "comfy_console_tail_start", "comfy_console_warnings_since",
    "comfy_exec_error_message",
    "comfy_fetch_output", "comfy_http_error_detail", "comfy_object_info",
    "comfy_poll_until_done", "comfy_submit_prompt", "contain_comfy_artifacts",
    "default_api_url", "discover_launch_cmd", "ensure_comfy",
    "find_node_by_class", "find_nodes_by_class", "free_comfy_vram",
    "history_execution_error", "interrupt_comfy", "next_node_id",
    "POLL_CANCELLED", "POLL_EXEC_ERROR", "POLL_FINISHED", "POLL_TIMEOUT",
    "preflight_models", "resolve_sampler_roles", "sanitize_comfy_url",
    "sanitize_comfy_url_checked",
    "set_seed_on", "set_seed_on_all",
    "SUBMIT_ERROR", "SUBMIT_HTTP_ERROR", "SUBMIT_NO_ID", "SUBMIT_OK",
    "SUBMIT_URL_ERROR", "load_config", "workflow_model_slots",
]


# Your personal workflow (untracked - which models/encoders you use stays
# private). Falls back to the committed example template, which uses the
# vanilla public FLUX stack; export your own from ComfyUI (Save → API format)
# as flux_workflow.json to customise.
_WORKFLOW_PATH = Path(__file__).parent / "flux_workflow.json"
_WORKFLOW_EXAMPLE_PATH = Path(__file__).parent / "flux_workflow.example.json"


def workflow_path() -> Path:
    # Resolution order: 1. a workflow the user selected for the image plugin
    # (uploaded + picked on the Image page), 2. the personal
    # flux_workflow.json, 3. the committed example.
    try:
        from localm.media_workflows import active_workflow_path
        selected = active_workflow_path("image")
        if selected is not None:
            return selected
    except Exception:
        pass
    return _WORKFLOW_PATH if _WORKFLOW_PATH.is_file() else _WORKFLOW_EXAMPLE_PATH


# GGUF UNet loader node classes whose `dequant_dtype` controls how the quantized
# weights are unpacked for compute.
_GGUF_UNET_LOADERS = ("UnetLoaderGGUF", "UnetLoaderGGUFAdvanced")

# Common NTFS/ext4 filename-component limit.
_MAX_LORA_NAME_LEN = 255


def is_safe_lora_name(name: str) -> bool:
    """True when *name* is safe to embed as a ComfyUI ``LoraLoader.lora_name``
    value.

    A LoRA name is never a local filesystem path - ComfyUI resolves it against
    its OWN models directory, not localm's - so this is a pure lexical
    predicate with no filesystem call: reject empty, a NUL byte, a value longer
    than _MAX_LORA_NAME_LEN, any path separator, a bare "." / ".." component,
    or a ':' anywhere in the name (a colon anywhere opens an NTFS Alternate
    Data Stream on a Windows-hosted ComfyUI).

    Called from EVERY entry point that can supply ``lora_name``, including the
    coder agent's ``generate_image`` tool, not only the HTTP image route."""
    if not name or len(name) > _MAX_LORA_NAME_LEN or "\x00" in name:
        return False
    if "/" in name or "\\" in name or name in (".", ".."):
        return False
    return ":" not in name


def apply_fast_dequant(workflow: dict) -> int:
    """Rewrite a slow ``dequant_dtype: "float32"`` to the loader's fast default.

    "default" lets ComfyUI-GGUF dequant to the model's own compute dtype
    (fp16/bf16). Only the "float32" value is touched; an explicit
    "float16"/"bfloat16"/"target" choice is left alone. Mutates *workflow* in
    place and returns how many loader nodes were changed."""
    changed = 0
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") in _GGUF_UNET_LOADERS:
            inputs = node.get("inputs")
            if isinstance(inputs, dict) and inputs.get("dequant_dtype") == "float32":
                inputs["dequant_dtype"] = "default"
                changed += 1
    return changed


# ---------------------------------------------------------------------------
#  Image generation
# ---------------------------------------------------------------------------


LATENT_SIZE_CLASSES = ("EmptyLatentImage", "EmptySD3LatentImage")


def apply_output_size(workflow: dict, width: int, height: int) -> bool:
    """Set the generated image's size on every empty-latent node of *workflow*
    (``LATENT_SIZE_CLASSES``) and, when at least one was set, on every
    ``ModelSamplingFlux`` node, whose positional embeddings must match. Returns
    False, leaving the workflow untouched, when it has no empty-latent node."""
    latents = find_nodes_by_class(workflow, *LATENT_SIZE_CLASSES)
    if not latents:
        return False
    for _nid, node in latents + find_nodes_by_class(workflow, "ModelSamplingFlux"):
        inputs = node.setdefault("inputs", {})
        inputs["width"] = int(width)
        inputs["height"] = int(height)
    return True


def _reroute(workflow: dict, src: tuple, new_src: list) -> None:
    """Repoint every input linked to ``[src_id, src_slot]`` onto *new_src*."""
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        for name, val in node.get("inputs", {}).items():
            if _is_link(val) and str(val[0]) == str(src[0]) and val[1] == src[1]:
                node["inputs"][name] = list(new_src)


def _build_image_workflow(
    workflow: dict,
    *,
    prompt: str,
    api_url: Optional[str] = None,
    guidance: Optional[float],
    negative_prompt: Optional[str],
    cfg: Optional[float],
    seed: int,
    clip_name1: Optional[str],
    clip_name2: Optional[str],
    lora_name: Optional[str],
    lora_strength_model: float,
    lora_strength_clip: float,
    input_image: Optional[Path],
    denoise: Optional[float],
    fast_dequant: bool,
    say,
    width: Optional[int] = None,
    height: Optional[int] = None,
    files: Optional[dict] = None,
    info: Optional[dict] = None,
    workflow_inputs: Optional[dict] = None,
    owner: bool = True,
    check_only: bool = False,
) -> tuple[bool, str, Optional[ci.PreparedInputs]]:
    """Shape the image workflow in place from the call's parameters. Uploads nothing.

    Returns ``(ok, message, prepared)``: ``ok=False`` with an error message when
    the workflow cannot be driven (a missing input file, an output size the
    workflow has no latent-size node to carry, a size given together with an
    input image, an img2img or LoRA request the graph has no loader for, a
    refused file key or workflow field, or a media loader the run needs with no
    file). ``prepared`` holds where each input file goes once uploaded (the
    img2img source and every file of *files*) and notes to show; None when
    ``ok`` is False. Nodes are found by class and by following links from the
    first sampler, never by node id. *check_only* shapes the graph for a model
    check: files and workflow fields are neither bound nor refused. *workflow_inputs*
    go first, so the call's own values win where both set an input (each such
    field is a note). *api_url* is not used."""
    warnings: list = []
    if (width is None) != (height is None):
        return False, "width and height must be given together.", None
    written: dict = {}
    if not check_only:
        try:
            ci.apply_workflow_inputs(workflow, workflow_inputs, info, owner=owner, media="image")
        except ci.WorkflowInputError as e:
            return False, str(e), None
        written = ci.workflow_field_values(workflow, workflow_inputs)
    if width is not None and height is not None:
        if input_image is not None:
            return False, ("An output size cannot be combined with an input image: "
                           "the output takes the input image's dimensions."), None
        if not apply_output_size(workflow, width, height):
            return False, (
                "The image workflow has no latent-size node "
                f"({', '.join(LATENT_SIZE_CLASSES)}), so the requested size "
                f"{width}x{height} cannot be applied. Request the workflow's own "
                "size, or add one of those nodes to the workflow."), None
    for path in [input_image, *(files or {}).values()]:
        if path is not None and not Path(path).is_file():
            return False, f"Input image not found: {path}", None

    if fast_dequant:
        if apply_fast_dequant(workflow):
            say("Using fast fp16 GGUF dequant (was float32) for speed; turn off "
                "'Fast GGUF dequant (fp16)' in Settings > Media > Image (or run: "
                "localm config comfy_fast_dequant false) to keep your workflow's value.")

    if clip_name1 is not None or clip_name2 is not None:
        for _, loader_node in find_nodes_by_class(
                workflow, "DualCLIPLoader", "DualCLIPLoaderGGUF"):
            if clip_name1 is not None:
                loader_node["inputs"]["clip_name1"] = clip_name1
            if clip_name2 is not None:
                loader_node["inputs"]["clip_name2"] = clip_name2
                if clip_name2.lower().endswith(".gguf"):
                    loader_node["class_type"] = "DualCLIPLoaderGGUF"
                else:
                    loader_node["class_type"] = "DualCLIPLoader"

    chain = ci.sampler_chain(workflow, info)
    head_id = chain[0] if chain else None
    files = dict(files or {})
    extra_bindings: list = []
    if input_image is not None:
        w, h = _image_dimensions(input_image)
        own = ci.img2img_loader(workflow, info)
        if own is not None:
            if own in files:
                return False, (f"Two files were given for \"{ci.node_title(workflow, own)}\": "
                               "the input image and an input file."), None
            files[own] = input_image
        else:
            vae = find_component_producer(workflow, "vae")
            if head_id is None or vae is None or not _is_link(
                    workflow[head_id].get("inputs", {}).get("latent_image")):
                return False, ("This image workflow has no image input, and no sampler "
                               "latent and VAE loader to encode an input image with."), None
            enc_id = next_node_id(workflow)
            workflow[enc_id] = {"inputs": {"vae": [vae[0], vae[1]]},
                                "class_type": "VAEEncode"}
            workflow[head_id]["inputs"]["latent_image"] = [enc_id, 0]
            extra_bindings.append({"key": "input_image", "path": input_image,
                                   "kind": "image", "node_id": enc_id,
                                   "input_name": "pixels", "title": "Input image",
                                   "new_loader": True})
            if denoise is None:
                denoise = 0.75
        for _, node in find_nodes_by_class(workflow, "ModelSamplingFlux"):
            node["inputs"]["width"], node["inputs"]["height"] = w, h
        if denoise is not None:
            set_on = [n for _, n in find_nodes_by_class(workflow, "BasicScheduler")
                      if "denoise" in n.get("inputs", {})]
            if not set_on and head_id is not None and "denoise" in workflow[head_id]["inputs"]:
                set_on = [workflow[head_id]]
            for node in set_on:
                node["inputs"]["denoise"] = denoise

    pos, neg = ci.sampler_text_nodes(workflow, head_id, info) if head_id else ([], [])
    if not ci.write_prompt(workflow, pos, prompt, info):
        warnings.append(ci.NO_PROMPT_WARNING)
    for ids, which in ((pos, "prompt"), (neg if negative_prompt else [], "negative prompt")):
        note = ci.prompt_spread_note(workflow, ids, info, which)
        if note:
            warnings.append(note)

    if guidance is not None:
        for _, node in find_nodes_by_class(workflow, "FluxGuidance"):
            node["inputs"]["guidance"] = guidance

    if lora_name:
        if not is_safe_lora_name(lora_name):
            return False, f"Invalid LoRA name: {lora_name!r}", None
        model_src = find_component_producer(workflow, "model")
        clip_src = find_component_producer(workflow, "clip")
        if model_src is None or clip_src is None:
            return False, ("A LoRA needs a model loader and a text encoder loader in the "
                           "workflow, and this one has no such pair."), None
        left = [workflow[nid].get("class_type", "")
                for component in ("model", "clip")
                for nid, _slot in find_component_producers(workflow, component)[1:]
                if nid not in (model_src[0], clip_src[0])]
        if left:
            warnings.append(
                "The LoRA was applied to the first model and text encoder loader only; "
                f"these other loaders run without it: {', '.join(left)}.")
        lora_id = next_node_id(workflow)
        _reroute(workflow, model_src, [lora_id, 0])
        _reroute(workflow, clip_src, [lora_id, 1])
        workflow[lora_id] = {
            "inputs": {"model": [model_src[0], model_src[1]],
                       "clip": [clip_src[0], clip_src[1]],
                       "lora_name": lora_name,
                       "strength_model": lora_strength_model,
                       "strength_clip": lora_strength_clip},
            "class_type": "LoraLoader",
        }

    if cfg is not None:
        ci.set_chain_value(workflow, chain, "cfg", cfg)
    if negative_prompt:
        if neg:
            ci.write_prompt(workflow, neg, negative_prompt, info)
        else:
            guider_link = workflow[head_id]["inputs"].get("guider") if head_id else None
            guider = (workflow.get(str(guider_link[0]))
                      if guider_link is not None and _is_link(guider_link) else None)
            clip_link = (workflow[pos[0]].get("inputs", {}).get("clip") if pos else None)
            if (isinstance(guider, dict) and guider.get("class_type") == "BasicGuider"
                    and _is_link(clip_link)):
                neg_text_id = next_node_id(workflow)
                workflow[neg_text_id] = {"inputs": {"text": negative_prompt, "clip": clip_link},
                                         "class_type": "CLIPTextEncode"}
                negative_link = [neg_text_id, 0]
                if find_nodes_by_class(workflow, "FluxGuidance"):
                    neg_guid_id = next_node_id(workflow)
                    workflow[neg_guid_id] = {
                        "inputs": {"guidance": guidance if guidance is not None else 3.5,
                                   "conditioning": [neg_text_id, 0]},
                        "class_type": "FluxGuidance"}
                    negative_link = [neg_guid_id, 0]
                guider["class_type"] = "CFGGuider"
                guider["inputs"] = {"model": guider["inputs"]["model"],
                                    "positive": guider["inputs"]["conditioning"],
                                    "negative": negative_link,
                                    "cfg": cfg if cfg is not None else 3.5}
            else:
                warnings.append(ci.NO_NEGATIVE_WARNING)

    set_seed_on_all(workflow, seed)
    if check_only:
        return True, "", ci.PreparedInputs([], warnings)
    warnings.extend(ci.overridden_fields(workflow, written))
    try:
        bindings = ci.bind_media_inputs(workflow, files, info)
    except ci.MediaInputError as e:
        return False, str(e), None
    return True, "", ci.PreparedInputs(extra_bindings + bindings, warnings,
                                      ci.sent_fields(workflow, workflow_inputs))


def _write_image_sidecar(
    output_path: Path,
    *,
    prompt: str,
    negative_prompt: Optional[str],
    cfg: Optional[float],
    seed: int,
    guidance: Optional[float],
    lora_name: Optional[str],
    lora_strength_model: float,
    lora_strength_clip: float,
    input_image: Optional[Path],
    denoise: Optional[float],
    clip_name1: Optional[str],
    clip_name2: Optional[str],
    start_time: float,
    comfy_console_warning: Optional[str] = None,
    comfy_console_checked: bool = False,
    record: Optional[dict] = None,
) -> str:
    """Write the ``<output>.json`` reproducibility sidecar next to the image.

    Returns a warning string on a write failure, else "".

    ``lora_name``/``lora_strength_model``/``lora_strength_clip`` record what
    was REQUESTED, not confirmed applied: ComfyUI can silently skip a
    mismatched LoRA (or checkpoint/VAE/CLIP weights) and still report success.
    ``comfy_console_warning`` and ``comfy_console_checked`` together
    distinguish three states:
      - checked=True,  warning present  -> localm SAW ComfyUI report a
        mismatch during this generation.
      - checked=True,  warning absent   -> localm read ComfyUI's console and
        found no KNOWN silent-partial-apply pattern (not a guarantee nothing
        was skipped - only that nothing in _COMFY_SILENT_PARTIAL_APPLY_PATTERNS
        matched).
      - checked=False, warning absent   -> localm could not read the console
        at all (a remote or already-running ComfyUI it did not launch
        itself) - this says NOTHING about whether anything was skipped."""
    try:
        sidecar = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "cfg": (cfg if cfg is not None else 3.5) if negative_prompt else None,
            "seed": seed,
            "guidance": guidance,
            "lora_name": lora_name,
            "lora_strength_model": lora_strength_model if lora_name else None,
            "lora_strength_clip": lora_strength_clip if lora_name else None,
            "comfy_console_warning": comfy_console_warning,
            "comfy_console_checked": comfy_console_checked,
            "input_image": str(input_image) if input_image else None,
            "denoise": (denoise if denoise is not None else 0.75)
                       if input_image else None,
            "clip_name1": clip_name1,
            "clip_name2": clip_name2,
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
        return ("WARNING: the reproducibility sidecar could not "
                f"be saved ({e}); the image itself was saved.")
    return ""


def generate_image(
    prompt: str,
    output_path: Path,
    *,
    api_url: str = "http://127.0.0.1:8188",
    guidance: Optional[float] = None,
    negative_prompt: Optional[str] = None,
    cfg: Optional[float] = None,
    seed: Optional[int] = None,
    clip_name1: Optional[str] = None,
    clip_name2: Optional[str] = None,
    model_overrides: Optional[dict] = None,
    lora_name: Optional[str] = None,
    lora_strength_model: float = 1.0,
    lora_strength_clip: float = 0.5,
    input_image: Optional[Path] = None,
    images: Optional[dict] = None,
    workflow_inputs: Optional[dict] = None,
    owner: bool = True,
    denoise: Optional[float] = None,
    localm_url: Optional[str] = None,
    instance_token: Optional[str] = None,
    max_poll_seconds: int = 1800,
    write_sidecar: bool = True,
    launch_cmd: Optional[str] = None,
    workdir: Optional[str] = None,
    comfy_output_dir: Optional[str] = None,
    delete_outputs: bool = False,
    containment_required: bool = False,
    swap: bool = True,
    fast_dequant: bool = True,
    cancel_check: Optional[callable] = None,
    placement: Optional[dict] = None,
    on_progress: Optional[callable] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> tuple[bool, str]:
    """
    Generate an image from *prompt* and save it to *output_path*.

    Parameters
    ----------
    prompt
        Descriptive text prompt.  For img2img, describe what to *change*
        rather than the full scene - the base image already provides structure.
    output_path
        Destination file (PNG).  Parent directories are created if needed.
    api_url
        ComfyUI base URL.  Defaults to ``http://127.0.0.1:8188``.  A value passed
        here is used as given: the FLUX_API_URL, managed-instance and configured-URL
        resolution happens in ``default_api_url()``, which a caller that passes this
        parameter bypasses.
    guidance
        FluxGuidance scale.  None keeps the workflow's own default (~3.5).
    negative_prompt
        Things to steer away from (e.g. ``"old, mature, middle-aged"``).
        A real negative requires classifier-free guidance, so when this is
        set the workflow's single-pass ``BasicGuider`` is swapped for a
        ``CFGGuider`` with a dedicated negative branch and ``cfg`` > 1 (see
        below).  This roughly doubles inference time (two forward passes per
        step).  Leave it None to keep the fast single-pass path.
    cfg
        Classifier-free guidance scale for the negative branch.  Only used
        when *negative_prompt* is set; ``None`` defaults to 3.5.  A value of
        1.0 disables the negative entirely (the negative branch is ignored),
        higher values push harder away from it.  Note: guidance-*distilled*
        FLUX (the vanilla dev checkpoint) tends to over-saturate at cfg > 1;
        de-distilled checkpoints (e.g. the "unchained" variants) handle it
        cleanly.  Distinct from *guidance*, which is FLUX's own distilled
        guidance embedding and applies to both branches.
    seed
        Noise seed for reproducible outputs.  Randomised if not given.
    clip_name1
        Override the CLIP-L encoder filename in the workflow.
        Useful for comparing encoder variants without editing the workflow JSON.
    clip_name2
        Override the T5 encoder filename.  If the name ends in ``.gguf``,
        the node is automatically switched to ``DualCLIPLoaderGGUF``.
    model_overrides
        Generic per-node model-slot overrides: ``{node_id: {input_name: value}}``,
        the shape ``localm.media.comfy_client.workflow_model_slots()`` returns
        slots in. Lets a caller override ANY model-file combo in the active
        workflow (the base UNET/checkpoint, VAE, or anything else a custom
        workflow adds) - not just clip_name1/clip_name2/lora_name, which only
        cover the shipped template's own encoder/LoRA slots. Applied before any
        other workflow shaping, so a later explicit clip_name1/clip_name2/
        lora_name still wins if both are given for the same field.
    lora_name
        LoRA filename to inject (optional).
    lora_strength_model
        How strongly the LoRA patches the UNet weights (default 1.0).
        This is the main lever for unlock/style LoRAs.
    lora_strength_clip
        How strongly the LoRA patches the text encoder (default 0.5).
        Lower than model strength is usually correct for unlock LoRAs -
        the base CLIP already understands the vocabulary.
    images
        ``{key: path}`` files for the workflow's own image loaders: a loader's
        node id, its title or a role (``start_image``, ``end_image``).
    workflow_inputs
        ``{node_id: {input_name: value}}`` values for the workflow's own fields,
        checked against ComfyUI's node list.
    owner
        Whether the caller may set single-line text fields.
    input_image
        Path to an existing image to use as the starting point (img2img mode).
        When provided, FLUX refines this image guided by *prompt* instead of
        generating from noise.  Output dimensions match the input image.
    denoise
        How much to change the input image (img2img only).
        0.0 = no change, 1.0 = completely new image.
        Defaults to 0.75 when *input_image* is set and not explicitly given.
        Ignored in txt2img mode.
    localm_url
        localm server URL (e.g. ``http://127.0.0.1:8642/v1``) to unload
        before generation so FLUX gets the full VRAM budget.
        Reads ``LOCALM_URL`` env var if None.  Skipped silently when unset.
    instance_token
        This server's own attach token, forwarded to the ``localm_url``
        unload call so it authenticates on a keyless (open-mode) server too -
        see ``selfclient.self_request``'s docstring. Only used as a fallback
        when no owner API key is configured.
    width, height
        Output size in pixels, given together. None keeps the workflow's own
        size. Applied to the workflow's empty-latent nodes; a workflow without
        one fails with a message rather than ignoring the size. Cannot be
        combined with *input_image*, whose dimensions the output takes.
    max_poll_seconds
        Timeout waiting for ComfyUI to finish (default 30 minutes).
    write_sidecar
        Write a ``<output>.json`` sidecar with the prompt and settings so
        the image can be reproduced.  Pass False in privacy mode. The image's
        own PNG metadata is stripped either way, so the sidecar is the only
        file on disk that records the prompt.
    delete_outputs
        Remove ComfyUI's copies: its history entry and its output file after a
        fetch, and the uploaded *input_image* on every way out of this function
        (see ``UploadedInputCopy``). A copy that stays is named in the message.
    containment_required
        With *delete_outputs*, a ComfyUI copy or history entry that could not
        be removed fails the generation: ``(False, "Output withheld: ...")``.

    Returns
    -------
    (ok, message)
        ``ok=True`` and a success description, or ``ok=False`` and an error.
    """
    from localm.console import SafeConsole as Console
    from rich.markup import escape
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    _con = Console()

    def _say(text: str) -> None:
        if on_progress:
            try:
                on_progress(text)
            except Exception:
                pass
        else:
            _con.print(f"[dim]{escape(text)}[/dim]")

    if lora_name and not is_safe_lora_name(lora_name):
        return False, f"Invalid LoRA name: {lora_name!r}"

    # 0. Make sure ComfyUI is up (auto-launching when configured), before the
    # LLM unload below.
    ok, msg = ensure_comfy(api_url, on_progress=_say,
                           launch_cmd=launch_cmd, workdir=workdir)
    if not ok:
        return False, msg

    # The LLM unload (the VRAM handoff) runs only after the workflow is built
    # and the model preflight passes - see step 9b.

    # 2. Load workflow template (personal flux_workflow.json if present,
    # else the committed example)
    try:
        workflow = json.loads(workflow_path().read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"Failed to load FLUX workflow template: {e}"
    if model_overrides:
        apply_model_overrides(workflow, model_overrides)

    # 2a-9. Shape the FLUX workflow from the call's parameters (perf dequant,
    # encoder overrides, img2img, prompt / guidance / LoRA / negative injection,
    # seed). Seed is resolved (or randomised) up front so it lands in the sidecar.
    seed = seed if seed is not None else random.randint(1, 10 ** 12)
    node_info = _comfy_client.comfy_object_info(api_url)
    ok, msg, prepared = _build_image_workflow(
        workflow,
        prompt=prompt,
        api_url=api_url,
        guidance=guidance,
        negative_prompt=negative_prompt,
        cfg=cfg,
        seed=seed,
        clip_name1=clip_name1,
        clip_name2=clip_name2,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
        input_image=input_image,
        denoise=denoise,
        fast_dequant=fast_dequant,
        say=_say,
        width=width,
        height=height,
        files=images,
        info=node_info,
        workflow_inputs=workflow_inputs,
        owner=owner,
    )
    if not ok:
        return False, msg
    warnings = prepared.warnings if prepared is not None else []
    for note in warnings:
        _say(note)

    input_copy = UploadedInputCopy(None, api_url, delete_outputs=delete_outputs,
                                   comfy_output_dir=comfy_output_dir,
                                   comfy_workdir=workdir)

    def _run_job() -> tuple[bool, str]:
        # 9a. Pre-submit model validation against ComfyUI /object_info: confirm each
        # loader's model file exists (auto-substituting an unambiguous precision
        # variant) and fail with the exact missing filename, before the LLM unload
        # below. Best-effort: a no-op when /object_info is unreachable.
        pf_ok, pf_msg = preflight_models(workflow, api_url, on_progress=_say, info=node_info)
        if not pf_ok:
            return False, pf_msg

        up_ok, up_msg = ci.upload_bindings(
            workflow, prepared, lambda path, kind: _upload_image(Path(path), api_url)
            if kind == "image" else upload_input(Path(path), api_url, kind),
            input_copy.add)
        if not up_ok:
            return False, up_msg

        # 8c. Per-component GPU placement (opt-in, multi-GPU only): apply the plan
        # from comfy_client.resolve_media_placement() to the built graph by
        # injecting the core Select*Device nodes, after preflight and just before
        # submit. A component whose loader is absent from this graph is reported to
        # the caller rather than dropped.
        if placement:
            for _note in inject_device_placement(workflow, placement):
                if on_progress and "could not place" in _note:
                    on_progress(_note)

        # 9b. Unload the chat LLM to free VRAM for FLUX, now that the workflow is valid.
        # Skipped when the caller decided the media model fits alongside the chat model
        # (swap=False), so the chat model stays hot.
        if swap:
            _localm_unload(localm_url, instance_token, on_failure=_say, label="image")

        # 9. Queue the prompt in ComfyUI. Mark 'now' in ComfyUI's own console log
        # FIRST (comfy_console_tail_start), so a partial-apply warning printed while
        # THIS prompt runs is attributable to this generation. None when localm did
        # not launch this ComfyUI itself, in which case
        # comfy_console_warnings_since() always reports [].
        console_tail_start = comfy_console_tail_start(api_url)
        kind, value = comfy_submit_prompt(api_url, workflow)
        if kind == SUBMIT_NO_ID:
            return False, (
                "ComfyUI accepted the request but returned no prompt_id.\n"
                "Check the ComfyUI console for workflow validation errors."
            )
        elif kind == SUBMIT_HTTP_ERROR:
            return False, (
                f"ComfyUI rejected the workflow (HTTP {value.code}):\n"
                f"{comfy_http_error_detail(value)}\n"
                "A model file missing from ComfyUI's models directory is the "
                "usual cause - check the names in your workflow template."
            )
        elif kind == SUBMIT_URL_ERROR:
            return False, submit_unreachable(
                f"Could not connect to ComfyUI at {api_url}.\n"
                f"Error: {value}\n"
                "Make sure ComfyUI is running."
            )
        elif kind == SUBMIT_ERROR:
            return False, f"Error queuing prompt in ComfyUI: {value}"
        prompt_id = value
        input_copy.prompt_id = str(prompt_id)

        # 10. Poll /history with a visible progress spinner (CLI console only) and a
        # heartbeat on the job stream: the ComfyUI queue position while queued,
        # elapsed rendering time every 15s once running.
        start_time = time.time()
        filename = None
        subfolder = ""
        img_type = "output"

        with Progress(
            SpinnerColumn(),
            TextColumn("[dim]{task.description}[/dim]"),
            TimeElapsedColumn(),
            transient=True,
            console=_con,
        ) as progress:
            task_id = progress.add_task("Generating image…", total=None)
            _heartbeat = (comfy_wait_heartbeat(api_url, prompt_id, on_progress)
                          if on_progress else None)

            def _tick(elapsed: float) -> None:
                progress.update(task_id,
                                description=f"Generating image… ({int(elapsed)}s)")
                if _heartbeat is not None:
                    _heartbeat(elapsed)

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
            # Surface the last poll error (if any) so an unreachable ComfyUI reads
            # differently from one that was simply still working when time ran out.
            err_note = (f"; last error contacting ComfyUI: {payload}"
                        if payload is not None else "")
            return False, (f"Image generation timed out after "
                           f"{max_poll_seconds // 60} minutes{err_note}.")

        # status == POLL_FINISHED means ComfyUI reported no execution_error; a node
        # whose weights only partly matched is only a console warning there, and the
        # run still succeeds. Check for a KNOWN warning of that shape printed while
        # THIS prompt ran. console_checked reflects whether a read actually happened
        # just now, and is what drives the sidecar's comfy_console_checked below.
        console_checked, comfy_console_warnings = comfy_console_warnings_since(
            api_url, console_tail_start)

        # status == POLL_FINISHED: the saved image, else a preview.
        img_info = select_output_info(payload, ("images",))
        if img_info is not None:
            filename = img_info.get("filename")
            subfolder = img_info.get("subfolder", "")
            img_type = img_info.get("type", "output")

        if not filename:
            return False, (
                "Generation finished but no output image was found in ComfyUI history.\n"
                "Check the ComfyUI console - a SaveImage node error is likely."
            )

        # 11. Fetch image from ComfyUI /view, save locally
        try:
            info = {"filename": filename, "subfolder": subfolder, "type": img_type}
            output_sha256 = comfy_fetch_output(api_url, info, output_path, timeout=10)

            # Output containment (opt-in): clear ComfyUI's history entry and delete its
            # own on-disk copy ONLY when delete_outputs is set (user opted in, or
            # privacy mode forces no-trace). Default keeps ComfyUI's copies. Returns a
            # warning when a copy could not be removed.
            contain_warning = contain_comfy_artifacts(
                api_url, prompt_id, info,
                comfy_output_dir=comfy_output_dir,
                comfy_workdir=workdir,
                output_sha256=output_sha256,
                delete_outputs=delete_outputs,
            )
            if containment_required and contain_warning:
                return False, f"Output withheld: {contain_warning}"

            # Sidecar JSON: everything needed to reproduce or tweak this image,
            # saved as <output>.json next to it. Skipped when write_sidecar is
            # False; a write failure returns a warning.
            comfy_console_warning_text = ("; ".join(comfy_console_warnings)
                                          if comfy_console_warnings else None)

            sidecar_warning = ""
            if write_sidecar:
                sidecar_warning = _write_image_sidecar(
                    output_path,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    cfg=cfg,
                    seed=seed,
                    guidance=guidance,
                    lora_name=lora_name,
                    lora_strength_model=lora_strength_model,
                    lora_strength_clip=lora_strength_clip,
                    input_image=input_image,
                    denoise=denoise,
                    clip_name1=clip_name1,
                    clip_name2=clip_name2,
                    start_time=start_time,
                    comfy_console_warning=comfy_console_warning_text,
                    comfy_console_checked=console_checked,
                    record=prepared.record() if prepared is not None else None,
                )

            comfy_warning = (
                "WARNING: ComfyUI's own console reported: "
                + comfy_console_warning_text
                + ". The generation still completed, but the requested LoRA/model "
                  "weights may not have fully applied" + launch_log_hint(api_url) + "."
            ) if comfy_console_warning_text else ""

            combined = "\n".join(w for w in (
                contain_warning, comfy_warning, sidecar_warning,
                unfetched_outputs_note(payload, ("images",), img_info)) if w)
            return True, _with_warning(
                f"Image saved to {output_path} (seed {seed} - reuse it to reproduce)",
                combined)

        except Exception as e:
            return False, f"Failed to download generated image from ComfyUI: {e}"

    ok, message = input_copy.run(_run_job)
    if ok and warnings:
        message = _with_warning(message, "\n".join(warnings))
    return ok, message
