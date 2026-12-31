# SPDX-License-Identifier: AGPL-3.0-or-later
"""Backend selection and the ComfyUI (ACE-Step) backend for the music plugin.

``settings`` resolves the ``backend`` setting (``auto``, ``native`` or
``comfy``) through ``localm.media.backend_choice``. The native backend lives in
``backends/native.py``; the ComfyUI one is inline below.

Mirrors the image plugin's backend: a thin wrapper over the shared Comfy HTTP
plumbing fed with THIS plugin's per-plugin config (resolved through
``media_config``, honouring the "use config from" share-config selector). The
generic transport stays shared; only the config binding lives here, so a future
non-ComfyUI music backend is just another module selected by ``backend`` name.

Legacy global keys (comfy_launch_cmd / comfy_workdir / comfy_output_dir /
reload_llm_after_imagine) seed the defaults until the user saves per-plugin
values, so existing setups keep working with no migration step. api_url /
launch_cmd / workdir specifically - both the legacy global key AND this
plugin's own per-plugin comfy_blk override - are suppressed entirely while
the managed ComfyUI instance is active (comfy_target == "own" and installed;
see managed_comfy.managed_comfy_active). A per-plugin value set before the
user ever touched comfy_target, or before switching it back to "own", reads
identically to an intentional override, so it is suppressed as well. Only
comfy_target == "user" lets any of these three fields win - "own" means own.

Per-plugin output containment: the shared ``generate_music`` has no
``comfy_output_dir`` parameter, so the only way to feed it this plugin's own
output dir is the ``COMFY_OUTPUT_DIR`` env var that ``comfy._comfy_output_root``
resolves from. The backend therefore publishes the per-plugin value on that env
var for the duration of the generation (restoring whatever was there before), so
ComfyUI's on-disk copy AND any uploaded source actually get deleted rather than
the knob being silently ignored.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from localm import music_gen as _music_gen
from localm.image_gen import comfy as _comfy
from localm.media import backend_choice
from localm.media.comfy_client import weight_dtype_warning
from localm.media.comfy_client import configured_api_url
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
    """Resolve the music plugin's effective backend settings.

    ``backend`` is the backend that will run (``auto`` already resolved from
    config alone; ``prepare_for_job`` re-checks it); ``backend_choice`` is what
    is configured and ``backend_note`` says how ``auto`` resolved, or None.
    ``native`` is the native backend's own block, with ``native_runtime``
    (``auto``, ``cuda``, ``vulkan``, ``cpu`` or ``metal``), ``plan`` (use the
    ACE-Step planner) and ``lowvram`` read out of it."""
    block, warning = media_config.resolve_config("music", full_config)
    comfy_blk = block.get("comfy") if isinstance(block.get("comfy"), dict) else {}
    native_raw = block.get("native")
    native_blk: dict = native_raw if isinstance(native_raw, dict) else {}
    backend_choice_value = str(block.get("backend") or "auto").strip().lower() or "auto"
    # When the configured backend cannot be loaded the job still falls back to
    # comfy (best-effort), and the warning says so instead of reporting the
    # chosen backend as active.
    warning = media_config.combine_warnings(
        warning, media_config.backend_unavailable_warning(
            str(__package__),
            "comfy" if backend_choice_value == "auto" else backend_choice_value))
    # When the managed ComfyUI instance is selected ("own"), neither the
    # per-plugin comfy.* fields nor the legacy global launch_cmd/workdir keys
    # may be honoured - any of them defeats ensure_comfy()'s managed-routing
    # branch, which only engages when the caller passes NOTHING.
    # _comfy.default_api_url() itself resolves to the managed instance's URL
    # whenever own_active is True.
    own_active = managed_comfy_active(full_config)
    api_url = configured_api_url(full_config, (comfy_blk or {}).get("api_url")) \
        or _comfy.default_api_url()
    # Sanitise the RESOLVED url: a per-plugin comfy.api_url short-circuits
    # before default_api_url()'s guard, so an admin-set link-local/metadata
    # host would otherwise reach the outbound comfy calls. The _checked variant
    # also surfaces a guard fallback through this settings() warning channel
    # instead of only the debug log.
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
        backend_choice_value, full_config, comfy_blk or {}, api_url, "Music",
        native_name="ACE-Step")
    return {
        "backend": backend_name,
        "backend_choice": backend_choice_value,
        "backend_note": backend_note,
        "native": native_blk,
        "native_runtime": str(native_blk.get("runtime") or "auto").strip().lower() or "auto",
        "plan": native_blk.get("plan", True) is not False,
        "lowvram": native_blk.get("lowvram", False) is True,
        "api_url": api_url,
        "launch_cmd": launch_cmd,
        "workdir": workdir,
        "output_dir": comfy_blk.get("output_dir")
        or full_config.get("comfy_output_dir", "") or "",
        "reload_after": bool(block.get(
            "reload_llm_after_generate",
            full_config.get("reload_llm_after_imagine", True))),
        # Opt-in output containment: per-plugin "delete_outputs" wins, else the
        # global comfy_delete_outputs (default False = keep ComfyUI's own copy).
        # The backend facade forces it on in privacy mode.
        "delete_outputs": bool(comfy_blk.get(
            "delete_outputs", full_config.get("comfy_delete_outputs", False))),
        "float_type": float_type,
        "swap_policy": resolve_swap_policy(block, full_config),
        "vram_estimate_bytes": media_estimate_bytes("music", block),
        "warning": warning,
    }


def prepare_for_job(s: dict, full_config: dict) -> dict:
    """Finish resolving *s* (from ``settings``) for one generation, in the job's
    own thread: ``auto`` re-checked against a live ComfyUI
    (``backend_choice.refine_auto``), and a native job's
    ``vram_estimate_bytes`` taken from its model files unless the plugin sets
    ``vram_estimate_gb``. Returns *s*, updated in place."""
    backend_choice.refine_auto(s, "Music")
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
    """A native *s*'s ``native_engine`` ("koboldcpp" or "acestep_v1") set from its
    chosen DiT, and its ``vram_estimate_bytes`` set from the model files it
    resolves to; the estimate is left as is when the plugin sets
    ``vram_estimate_gb``, and nothing is set when the backend is not native.
    Returns *s*, updated in place."""
    if s.get("backend") != "native":
        return s
    from .backends import native
    s["native_engine"] = native._engine(s)
    if s["native_engine"] == "acestep_v1" and native.v1_loadable(s):
        reason = native.cpu_reason(s)
        s.pop("cpu_reason", None)
        if reason:
            s["cpu_reason"] = reason
            s["swap_policy"] = "never"
    s["held"] = native.held(s)
    block, _w = media_config.resolve_config("music", full_config)
    if isinstance(block.get("vram_estimate_gb"), (int, float)):
        return s
    s["vram_estimate_bytes"] = native.vram_estimate_bytes(s)
    return s


def generate_media(prompt: str, out_path: Path, *, on_progress=None,
                   before_generate=None, config: Optional[dict] = None,
                   **kwargs) -> tuple[bool, str, Path]:
    """Generate through the configured music backend, ComfyUI or not: the one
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
        before_generate=before_generate, config=cfg, **kwargs)


# --- ComfyUI (ACE-Step) reference implementation (default "comfy" backend) ---

def _comfy_ensure_available(s: dict, on_progress=None) -> tuple[bool, str]:
    return _comfy.ensure_comfy(
        s["api_url"], on_progress=on_progress,
        launch_cmd=s["launch_cmd"] or None, workdir=s["workdir"] or None)


def _comfy_free_vram(s: dict) -> bool:
    return _comfy.free_comfy_vram(s["api_url"])


def _comfy_model_slots(s: dict) -> Optional[list]:
    """Every model-file slot in the ACTIVE music workflow, resolved against the
    currently-reachable ComfyUI. None when ComfyUI is not reachable (the caller
    shows a clear message instead of a silently-empty picker)."""
    import json
    try:
        workflow = json.loads(_music_gen.comfy.workflow_path().read_text(encoding="utf-8"))
    except Exception:
        return None
    return _comfy.workflow_model_slots(workflow, s["api_url"])


def _comfy_model_roles(s: dict, roles: list) -> dict:
    """This plugin's model-picker payload: the live ComfyUI slots joined to the
    localm registry's ``model_type`` slice and to the roles the plugin declared
    through ``host.register_model_role``.

    This seam lives in the backend rather than the route: a future non-ComfyUI
    backend for this media type implements this one function, and the route, the
    GUI and the role contract are unchanged.

    One ComfyUI round trip and one registry read per call - both blocking, so the
    caller runs it off the event loop exactly as it already does for
    ``_comfy_model_slots``."""
    from localm.plugins import media_roles
    return media_roles.resolve_model_roles(_comfy_model_slots(s), roles)


def _comfy_generate(s: dict, tags: str, out_path: Path, *,
                    self_url: str, write_sidecar: bool, on_progress=None,
                    lyrics: Optional[str] = None,
                    duration_seconds: float = 120.0,
                    swap: bool = True,
                    cancel_check=None,
                    delete_outputs: Optional[bool] = None,
                    **kwargs) -> tuple[bool, str]:
    # delete_outputs: the backend facade passes the configured value, or True
    # in privacy mode; a direct call without it uses the configured value.
    if delete_outputs is None:
        delete_outputs = s.get("delete_outputs", False)
    # generate_music has no comfy_output_dir param; feed the per-plugin value
    # through the env var its containment step resolves from.
    with _comfy_output_dir_env(s.get("output_dir") or None):
        return _music_gen.generate_music(
            tags, out_path,
            lyrics=lyrics,
            duration_seconds=duration_seconds,
            api_url=s["api_url"],
            localm_url=self_url,
            on_progress=on_progress,
            write_sidecar=write_sidecar,
            launch_cmd=s["launch_cmd"] or None,
            workdir=s["workdir"] or None,
            float_type=s.get("float_type"),
            swap=swap,
            cancel_check=cancel_check,
            delete_outputs=delete_outputs,
            **kwargs,
        )


def native_choice_refusal(s: dict, choice: dict) -> Optional[str]:
    """Why a job's native model *choice* cannot apply to settings *s*: it lays over the
    built-in backend's models only. None when *choice* is empty or *s* is the built-in backend."""
    if not any(choice.values()) or supports(s, "SUPPORTS_JOB_OPTIONS"):
        return None
    return ("A native model choice (the diffusion model, --diffusion-model, native_models) applies "
            f"to the built-in music backend, but Settings > Media > Music has the backend set to "
            f"'{s.get('backend')}'. Switch the backend to the built-in one, or leave the model unset.")


def _comfy_refusal(*, acestep_v1=None, **_ignored) -> Optional[str]:
    """Why ComfyUI cannot honour a request: the ACE-Step v1 options apply to the native
    backend only. None otherwise."""
    if acestep_v1 is not None:
        return "The ACE-Step v1 options apply to the native backend only."
    return None


_COMFY_REF = SimpleNamespace(
    refusal=_comfy_refusal,
    ensure_available=_comfy_ensure_available,
    free_vram=_comfy_free_vram,
    generate=_comfy_generate,
    NEEDS_COMFY_SERVER=True,
    SUPPORTS_STEPS=True,
    EMBEDS_OUTPUT_METADATA=True,
)


# --- backend facade: dispatch to the configured backend ----------------------
# Shared with the image/video plugins - see media_config.make_backend_facade.

_facade = media_config.make_backend_facade(__package__, _COMFY_REF, "audio")
_impl = _facade.resolve
supports = _facade.supports


def is_comfy(s: dict) -> bool:
    """Whether *s* (from ``settings``) runs the ComfyUI backend, including a
    backend name that cannot be loaded, which falls back to ComfyUI."""
    return _impl(s) is _COMFY_REF
ensure_available = _facade.ensure_available
free_vram = _facade.free_vram
generate = _facade.generate
