# SPDX-License-Identifier: AGPL-3.0-or-later
"""ComfyUI (Wan) backend for the video plugin.

Mirrors the image/music plugin backends: a thin wrapper over the shared Comfy
HTTP plumbing fed with THIS plugin's per-plugin config (resolved through
``media_config``, honouring the "use config from" share-config selector). Only
the config binding lives here, so a future non-ComfyUI video backend is just
another module selected by ``backend`` name.

Legacy global keys (comfy_launch_cmd / comfy_workdir / comfy_output_dir /
reload_llm_after_imagine) seed the defaults until the user saves per-plugin
values. api_url / launch_cmd / workdir specifically - both the legacy global
key AND this plugin's own per-plugin comfy_blk override - are suppressed
entirely while the managed ComfyUI instance is active (comfy_target == "own"
and installed; see managed_comfy.managed_comfy_active). Only
comfy_target == "user" lets any of these three fields win.

Per-plugin output containment: the shared ``generate_video`` has no
``comfy_output_dir`` parameter, so the only way to feed it this plugin's own
output dir is the ``COMFY_OUTPUT_DIR`` env var that ``comfy._comfy_output_root``
resolves from. The backend publishes the per-plugin value on that env var for
the duration of the generation (restoring whatever was there before), so
ComfyUI's on-disk copy and any uploaded image-to-video source are deleted.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from localm import video_gen as _video_gen
from localm.image_gen import comfy as _comfy
from localm.media import backend_choice
from localm.media.comfy_client import weight_dtype_warning
from localm.media.managed_comfy import legacy_comfy_value, managed_comfy_active
from localm.plugins import media_config
from localm.vram import media_estimate_bytes, resolve_swap_policy


@contextlib.contextmanager
def _comfy_output_dir_env(output_dir: Optional[str]):
    """Publish the per-plugin ComfyUI output dir on ``COMFY_OUTPUT_DIR`` for the
    duration of the block, restoring the prior value afterwards.

    A no-op when no per-plugin output dir is configured, so a value inherited
    from the environment or global config keeps working untouched."""
    if not output_dir:
        yield
        return
    prev = os.environ.get("COMFY_OUTPUT_DIR")
    os.environ["COMFY_OUTPUT_DIR"] = output_dir
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("COMFY_OUTPUT_DIR", None)
        else:
            os.environ["COMFY_OUTPUT_DIR"] = prev


def settings(full_config: dict) -> dict:
    """Resolve the video plugin's effective backend settings."""
    block, warning = media_config.resolve_config("video", full_config)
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
    # per-plugin comfy.* fields nor the legacy global launch_cmd/workdir keys
    # may be honoured: ensure_comfy()'s managed-routing branch engages only
    # when the caller passes NOTHING. _comfy.default_api_url() itself resolves
    # to the managed instance's URL whenever own_active is True.
    own_active = managed_comfy_active(full_config)
    api_url = ("" if own_active else comfy_blk.get("api_url")) \
        or (None if own_active else full_config.get("comfy_api_url")) \
        or _comfy.default_api_url()
    # Sanitise the RESOLVED url: a per-plugin comfy.api_url short-circuits
    # before default_api_url()'s guard, so an admin-set link-local/metadata
    # host would otherwise reach the outbound comfy calls. The _checked variant
    # also surfaces a guard fallback through this settings() warning channel
    # rather than only the debug log.
    api_url, url_warning = _comfy.sanitize_comfy_url_checked(api_url.rstrip("/"))
    warning = media_config.combine_warnings(warning, url_warning)
    float_type = (comfy_blk or {}).get("float_type") or full_config.get("comfy_float_type")
    warning = media_config.combine_warnings(
        warning, weight_dtype_warning(float_type))
    launch_cmd = "" if own_active else (
        comfy_blk.get("launch_cmd")
        or legacy_comfy_value("comfy_launch_cmd", full_config) or "")
    workdir = "" if own_active else (
        comfy_blk.get("workdir")
        or legacy_comfy_value("comfy_workdir", full_config) or "")
    backend_name, backend_note = backend_choice.resolve(
        backend_choice_value, full_config, comfy_blk or {}, api_url, "Video")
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
        # Opt-in output containment: per-plugin delete_outputs wins, else the
        # global comfy_delete_outputs (default False = keep ComfyUI's own copy).
        # The backend facade forces it on in privacy mode.
        "delete_outputs": bool(comfy_blk.get(
            "delete_outputs", full_config.get("comfy_delete_outputs", False))),
        "float_type": float_type,
        "reload_after": bool(block.get(
            "reload_llm_after_generate",
            full_config.get("reload_llm_after_imagine", True))),
        "swap_policy": resolve_swap_policy(block, full_config),
        "vram_estimate_bytes": media_estimate_bytes("video", block),
        "warning": warning,
    }


def preview_high_noise(model: str, high_noise_model: str) -> dict:
    """The model preview's part for the high-noise model *high_noise_model* beside
    the native model *model*: ``{"component": {"name", "auto"}, "notes": [...],
    "defaults"}``, the notes naming why the two do not pair (``native.pair_error``) or
    that their names look swapped (``native.swap_note``), the defaults those of the pair
    (None when the model cannot be read)."""
    from localm.media.sdcpp.files import display_name

    from .backends import native
    notes = [n for n in (native.pair_error(model, high_noise_model),
                         native.swap_note(model, high_noise_model)) if n]
    return {"component": {"name": display_name(high_noise_model), "auto": False},
            "notes": notes, "defaults": native.pair_defaults(model)}


def prepare_for_job(s: dict, full_config: dict) -> dict:
    """Finish resolving *s* (from ``settings``) for one generation, in the job's
    own thread: ``auto`` re-checked against a live ComfyUI
    (``backend_choice.refine_auto``), and a native job's
    ``vram_estimate_bytes`` taken from its model files unless the plugin sets
    ``vram_estimate_gb``. Returns *s*, updated in place."""
    backend_choice.refine_auto(s, "Video")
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
    block, _w = media_config.resolve_config("video", full_config)
    if isinstance(block.get("vram_estimate_gb"), (int, float)):
        return s
    from .backends import native
    s["vram_estimate_bytes"] = (native.vram_estimate_bytes(s)
                                or media_estimate_bytes("video", block))
    return s


def generate_media(prompt: str, out_path: Path, *, on_progress=None,
                   before_generate=None, config: Optional[dict] = None,
                   **kwargs) -> tuple[bool, str, Path]:
    """Generate through the configured video backend, ComfyUI or not: the one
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


# --- ComfyUI (Wan) reference implementation (the default "comfy" backend) ----

def _comfy_ensure_available(s: dict, on_progress=None) -> tuple[bool, str]:
    return _comfy.ensure_comfy(
        s["api_url"], on_progress=on_progress,
        launch_cmd=s["launch_cmd"] or None, workdir=s["workdir"] or None)


def _comfy_free_vram(s: dict) -> bool:
    return _comfy.free_comfy_vram(s["api_url"])


def _comfy_model_slots(s: dict) -> Optional[list]:
    """Every model-file slot in the ACTIVE video workflow, resolved against the
    currently-reachable ComfyUI. None when ComfyUI is not reachable (the caller
    shows a clear message instead of a silently-empty picker)."""
    import json
    try:
        workflow = json.loads(_video_gen.comfy.workflow_path().read_text(encoding="utf-8"))
    except Exception:
        return None
    return _comfy.workflow_model_slots(workflow, s["api_url"])


def _comfy_model_roles(s: dict, roles: list) -> dict:
    """This plugin's model-picker payload: the live ComfyUI slots joined to the
    localm registry's ``model_type`` slice and to the roles the plugin declared
    through ``host.register_model_role``.

    One ComfyUI round trip and one registry read per call, both blocking, so
    the caller must run it off the event loop."""
    from localm.plugins import media_roles
    return media_roles.resolve_model_roles(_comfy_model_slots(s), roles)


def _comfy_generate(s: dict, prompt: str, out_path: Path, *,
                    self_url: str, write_sidecar: bool, on_progress=None,
                    input_image: Optional[Path] = None,
                    swap: bool = True,
                    delete_outputs: Optional[bool] = None,
                    cancel_check=None,
                    **kwargs) -> tuple[bool, str]:
    # delete_outputs: the backend facade passes the configured value, or True
    # in privacy mode; a direct call without it uses the configured value.
    if delete_outputs is None:
        delete_outputs = bool(s.get("delete_outputs", False))
    # generate_video has no comfy_output_dir param; feed the per-plugin value
    # through the env var its containment step resolves from. This also cleans
    # up the uploaded image-to-video source, since the input/ dir is located
    # relative to the resolved output dir.
    with _comfy_output_dir_env(s.get("output_dir") or None):
        return _video_gen.generate_video(
            prompt, out_path,
            input_image=input_image,
            api_url=s["api_url"],
            localm_url=self_url,
            on_progress=on_progress,
            write_sidecar=write_sidecar,
            launch_cmd=s["launch_cmd"] or None,
            workdir=s["workdir"] or None,
            float_type=s.get("float_type"),
            swap=swap,
            delete_outputs=delete_outputs,
            cancel_check=cancel_check,
            **kwargs,
        )


_COMFY_REF = SimpleNamespace(
    ensure_available=_comfy_ensure_available,
    free_vram=_comfy_free_vram,
    generate=_comfy_generate,
    NEEDS_COMFY_SERVER=True,
    SUPPORTS_STEPS=True,
    EMBEDS_OUTPUT_METADATA=True,
)


# --- backend facade: dispatch to the configured backend ----------------------
# Shared with the image/music plugins - see media_config.make_backend_facade.

_facade = media_config.make_backend_facade(__package__, _COMFY_REF, "video")
_impl = _facade.resolve
supports = _facade.supports
ensure_available = _facade.ensure_available
free_vram = _facade.free_vram
generate = _facade.generate
