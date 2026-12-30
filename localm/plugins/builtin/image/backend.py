# SPDX-License-Identifier: AGPL-3.0-or-later
"""ComfyUI backend for the image plugin.

Thin wrapper over the shared Comfy HTTP plumbing (``localm.image_gen.comfy``)
that feeds it THIS plugin's per-plugin config (resolved through
``media_config``, honouring the "use config from" share-config selector). The
generic transport stays shared; only the config binding lives here.

Legacy global keys (comfy_launch_cmd / comfy_workdir / comfy_output_dir /
reload_llm_after_imagine) seed the defaults until the user saves per-plugin
values. api_url / launch_cmd / workdir specifically - both the legacy global
key AND this plugin's own per-plugin comfy_blk override - are suppressed
entirely while the managed ComfyUI instance is active (comfy_target == "own"
and installed; see managed_comfy.managed_comfy_active). Only
comfy_target == "user" lets any of these three fields win.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from localm.image_gen import comfy as _comfy
from localm.media import backend_choice
from localm.media.managed_comfy import legacy_comfy_value, managed_comfy_active
from localm.plugins import media_config
from localm.vram import media_estimate_bytes, resolve_swap_policy


def settings(full_config: dict) -> dict:
    """Resolve the image plugin's effective backend settings.

    ``backend`` is the backend that will run (``auto`` already resolved);
    ``backend_choice`` is what is configured and ``backend_note`` says how
    ``auto`` resolved, or None. ``native`` is the native backend's own block."""
    block, warning = media_config.resolve_config("image", full_config)
    comfy_blk = block.get("comfy") if isinstance(block.get("comfy"), dict) else {}
    native_blk = block.get("native") if isinstance(block.get("native"), dict) else {}
    backend_choice_value = str(block.get("backend") or "auto").strip().lower() or "auto"
    # When the configured backend cannot be loaded the job falls back to comfy
    # and the returned warning says so.
    warning = media_config.combine_warnings(
        warning, media_config.backend_unavailable_warning(
            str(__package__),
            "comfy" if backend_choice_value == "auto" else backend_choice_value))
    # When the managed ComfyUI instance is selected ("own"), neither the
    # per-plugin comfy.* fields nor the legacy global comfy_api_url /
    # comfy_launch_cmd / comfy_workdir are honoured here: ensure_comfy()'s
    # managed-routing branch only engages when the caller passes NOTHING. Only
    # comfy_target == "user" lets any of these win. _comfy.default_api_url()
    # resolves to the managed instance's URL whenever own_active is True.
    own_active = managed_comfy_active(full_config)
    api_url = ("" if own_active else comfy_blk.get("api_url")) \
        or (None if own_active else full_config.get("comfy_api_url")) \
        or _comfy.default_api_url()
    # Sanitize the RESOLVED value, not just the default_api_url fallback: a
    # per-plugin comfy.api_url (or the global comfy_api_url) otherwise
    # short-circuits before default_api_url()'s own guard, letting an
    # admin-set link-local/metadata host reach the outbound comfy calls.
    # Idempotent for the already-guarded default path. The _checked variant
    # surfaces a guard fallback through this settings() warning channel as
    # well as the debug log.
    api_url, url_warning = _comfy.sanitize_comfy_url_checked(api_url.rstrip("/"))
    warning = media_config.combine_warnings(warning, url_warning)
    launch_cmd = "" if own_active else (
        comfy_blk.get("launch_cmd")
        or legacy_comfy_value("comfy_launch_cmd", full_config) or "")
    workdir = "" if own_active else (
        comfy_blk.get("workdir")
        or legacy_comfy_value("comfy_workdir", full_config) or "")
    backend_name, backend_note = backend_choice.resolve(
        backend_choice_value, full_config, comfy_blk or {}, api_url, "Image")
    return {
        "backend": backend_name,
        "backend_choice": backend_choice_value,
        "backend_note": backend_note,
        "native": native_blk,
        "api_url": api_url,
        "launch_cmd": launch_cmd,
        "workdir": workdir,
        "output_dir": comfy_blk.get("output_dir")
        or full_config.get("comfy_output_dir", "") or "",
        "reload_after": bool(block.get(
            "reload_llm_after_generate",
            full_config.get("reload_llm_after_imagine", True))),
        "fast_dequant": bool(comfy_blk.get(
            "fast_dequant", full_config.get("comfy_fast_dequant", True))),
        "delete_outputs": bool(comfy_blk.get(
            "delete_outputs", full_config.get("comfy_delete_outputs", False))),
        "swap_policy": resolve_swap_policy(block, full_config),
        "vram_estimate_bytes": media_estimate_bytes("image", block),
        "warning": warning,
    }


def recommended_defaults() -> dict:
    """``{file name: {"steps", "cfg_scale", "width", "height"}}`` for the curated
    native models: what a job uses for them when nothing else is set."""
    from .backends import native
    return {r.file: {"steps": r.steps, "cfg_scale": r.cfg_scale, "width": r.width,
                     "height": r.height} for r in native.RECOMMENDED_MODELS}


def prepare_for_job(s: dict, full_config: dict) -> dict:
    """Finish resolving *s* (from ``settings``) for one generation, in the job's
    own thread: ``auto`` re-checked against a live ComfyUI
    (``backend_choice.refine_auto``), and a native job's
    ``vram_estimate_bytes`` taken from its model files unless the plugin sets
    ``vram_estimate_gb``. Returns *s*, updated in place."""
    backend_choice.refine_auto(s, "Image")
    return _set_vram_estimate(s, full_config)


def apply_job_choice(s: dict, choice: dict, full_config: dict) -> dict:
    """*s* (from ``prepare_for_job``) with one job's native model *choice*
    laid over it (``native_models.apply_choice``, a copy), and its
    ``vram_estimate_bytes`` taken again for the models that job runs, by the
    same rule as ``prepare_for_job``. *s* itself when *choice* is empty."""
    if not choice:
        return s
    from localm.media.native_models import apply_choice
    return _set_vram_estimate(apply_choice(s, choice), full_config)


def _set_vram_estimate(s: dict, full_config: dict) -> dict:
    """A native *s*'s ``native_engine`` ("sdcpp"), and its ``vram_estimate_bytes`` set
    from the model files it resolves to, or the plugin default when they do not resolve;
    ``held`` is the model its engine holds now (``SdRunner.held``);
    the estimate is left as is when the plugin sets ``vram_estimate_gb``.
    Returns *s*, updated in place."""
    if s.get("backend") != "native":
        return s
    s["native_engine"] = "sdcpp"
    from localm.media.sdcpp.shared import runner
    s["held"] = runner.held()
    block, _w = media_config.resolve_config("image", full_config)
    if isinstance(block.get("vram_estimate_gb"), (int, float)):
        return s
    from .backends import native
    s["vram_estimate_bytes"] = (native.vram_estimate_bytes(s)
                                or media_estimate_bytes("image", block))
    return s


def generate_media(prompt: str, out_path: Path, *, on_progress=None,
                   before_generate=None, config: Optional[dict] = None,
                   **kwargs) -> tuple[bool, str, Path]:
    """Generate through the configured image backend, ComfyUI or not: the one
    entry point for the chat REPL, the CLI, the coder tool and the MCP tool.

    Returns ``(ok, message, path)``, where *path* is *out_path* with the
    backend's file suffix. Runs the configuration notes, the backend's request
    refusal, ``ensure_available``, *before_generate* (e.g. unloading a chat
    model), then ``generate`` with *kwargs* (the metadata strip runs there), and
    always releases the backend's VRAM afterwards. *on_progress* receives every
    status line. ``privacy=True`` withholds a file whose metadata strip
    failed."""
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    s = prepare_for_job(settings(cfg), cfg)
    return media_config.generate_media(
        sys.modules[__name__], s, prompt, out_path, on_progress=on_progress,
        before_generate=before_generate, **kwargs)


# --- ComfyUI reference implementation (the default "comfy" backend, I1) ------

def _comfy_ensure_available(s: dict, on_progress=None) -> tuple[bool, str]:
    return _comfy.ensure_comfy(
        s["api_url"], on_progress=on_progress,
        launch_cmd=s["launch_cmd"] or None, workdir=s["workdir"] or None)


def _comfy_free_vram(s: dict) -> bool:
    return _comfy.free_comfy_vram(s["api_url"])


def _comfy_model_slots(s: dict) -> Optional[list]:
    """Every model-file slot in the ACTIVE image workflow, resolved against the
    currently-reachable ComfyUI. None when ComfyUI is not reachable (the caller
    shows a clear message instead of a silently-empty picker)."""
    import json
    try:
        workflow = json.loads(_comfy.workflow_path().read_text(encoding="utf-8"))
    except Exception:
        return None
    return _comfy.workflow_model_slots(workflow, s["api_url"])


def _comfy_model_roles(s: dict, roles: list) -> dict:
    """This plugin's model-picker payload: the live ComfyUI slots joined to the
    localm registry's ``model_type`` slice and to the roles the plugin declared
    through ``host.register_model_role``.

    One ComfyUI round trip and one registry read per call, both blocking: the
    caller runs it off the event loop."""
    from localm.plugins import media_roles
    return media_roles.resolve_model_roles(_comfy_model_slots(s), roles)


def _comfy_lora_options(s: dict) -> Optional[list]:
    """LoRA filenames the live ComfyUI currently has installed (``LoraLoader``'s
    ``lora_name`` combo from ``/object_info``). Independent of
    ``_comfy_model_slots`` / ``workflow_model_slots``, which only walk nodes
    already PRESENT in the active workflow JSON; the LoraLoader node is
    injected at generation time only when a LoRA is requested. None when
    ComfyUI is not reachable, matching ``_comfy_model_slots``'s reachability
    contract."""
    info = _comfy.comfy_object_info(s["api_url"])
    if info is None:
        return None
    return _comfy._combo_options(info.get("LoraLoader", {}), "lora_name") or []


def _comfy_generate(s: dict, prompt: str, out_path: Path, *,
                    self_url: str, write_sidecar: bool,
                    instance_token: Optional[str] = None,
                    guidance: Optional[float] = None,
                    cfg: Optional[float] = None,
                    negative_prompt: Optional[str] = None,
                    seed: Optional[int] = None,
                    input_image: Optional[Path] = None,
                    denoise: Optional[float] = None,
                    model_overrides: Optional[dict] = None,
                    lora_name: Optional[str] = None,
                    lora_strength_model: Optional[float] = None,
                    lora_strength_clip: Optional[float] = None,
                    swap: bool = True,
                    delete_outputs: Optional[bool] = None,
                    containment_required: bool = False,
                    cancel_check=None,
                    placement: Optional[dict] = None,
                    on_progress=None,
                    width: Optional[int] = None,
                    height: Optional[int] = None,
                    images: Optional[dict] = None,
                    workflow_inputs: Optional[dict] = None,
                    owner: bool = True) -> tuple[bool, str]:
    if delete_outputs is None:
        delete_outputs = bool(s.get("delete_outputs", False))
    # Forward the strength kwargs only when the caller set them; an unset
    # (None) strength keeps generate_image()'s own defaults.
    lora_kwargs = {}
    if lora_name:
        lora_kwargs["lora_name"] = lora_name
        if lora_strength_model is not None:
            lora_kwargs["lora_strength_model"] = lora_strength_model
        if lora_strength_clip is not None:
            lora_kwargs["lora_strength_clip"] = lora_strength_clip
    size_kwargs: dict[str, Any] = {}
    if width is not None and height is not None:
        size_kwargs = {"width": width, "height": height}
    return _comfy.generate_image(
        prompt, out_path,
        api_url=s["api_url"],
        guidance=guidance,
        cfg=cfg,
        negative_prompt=negative_prompt,
        seed=seed,
        input_image=input_image,
        denoise=denoise,
        model_overrides=model_overrides,
        localm_url=self_url,
        instance_token=instance_token,
        write_sidecar=write_sidecar,
        launch_cmd=s["launch_cmd"] or None,
        workdir=s["workdir"] or None,
        comfy_output_dir=s["output_dir"] or None,
        swap=swap,
        fast_dequant=s.get("fast_dequant", True),
        delete_outputs=delete_outputs,
        containment_required=containment_required,
        cancel_check=cancel_check,
        placement=placement,
        on_progress=on_progress,
        images=images,
        workflow_inputs=workflow_inputs,
        owner=owner,
        **lora_kwargs,
        **size_kwargs,
    )


_COMFY_REF = SimpleNamespace(
    ensure_available=_comfy_ensure_available,
    free_vram=_comfy_free_vram,
    generate=_comfy_generate,
    NEEDS_COMFY_SERVER=True,
    EMBEDS_OUTPUT_METADATA=True,
)


# --- backend facade: dispatch to the configured backend (the I1 seam) --------
# Shared with the music/video plugins - see media_config.make_backend_facade.

_facade = media_config.make_backend_facade(__package__, _COMFY_REF, "image")
_impl = _facade.resolve
supports = _facade.supports
ensure_available = _facade.ensure_available
free_vram = _facade.free_vram
generate = _facade.generate
