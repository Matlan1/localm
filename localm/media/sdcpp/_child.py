# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stable-diffusion.cpp worker process. Runs ONLY inside the child spawned
by ``runner.SdRunner``; owns the native library and the loaded model.

Protocol (two ``multiprocessing.Queue``s, tagged tuples). ``req_q``, one
command at a time:
    ("probe", {"runtime_dir", "extra_dirs"})
    ("load", {"runtime_dir", "extra_dirs", "ctx": {<context option fields>, ...,
                                                   "embeddings": ((name, path), ...)}})
    ("generate_image", {"prompt", "negative_prompt", "width", "height", "steps",
                        "cfg_scale", "guidance", "seed", "strength", "sample_method",
                        "scheduler", "clip_skip", "init_image", "loras",
                        "hires": {"upscaler", "model_path", "scale", "steps",
                                  "denoising_strength", "tile_size"},
                        "mask_image", "ref_images": [image, ...], "control_image",
                        "control_strength", "control_canny", "vae_tile_size"})
    (an image is {"width", "height", "channel", "data"}; a mask has 1 channel)
    ("generate_video", {"prompt", "negative_prompt", "width", "height", "video_frames",
                        "fps", "steps", "cfg_scale", "flow_shift", "seed",
                        "sample_method", "scheduler", "init_image", "end_image",
                        "moe_boundary", "high_noise_steps", "loras"})
    ("generate_video" with "high_noise_steps": the high-noise model runs that many of
     the "steps" and the low-noise model the rest, on one schedule of "steps")
    ("upscale_image", {"runtime_dir", "extra_dirs", "model_path", "image", "tile_size"})
    ("attention_rate", {"runtime_dir", "head_dim", "devices"})
    ("shutdown", None)

``resp_q``: zero or more events, then exactly one final reply per command:
    ("progress", {"phase", "step", "steps", "secs"})   event
    ("log", level, text)                                event, WARN and ERROR only
    ("preview", {"step", "steps", "width", "height", "png"})
                                                        event, a small PNG of the
                                                        in-progress image; only when
                                                        the request sets "preview"
    ("ok", value) | ("cancelled", message) | ("error", message)   final
    ("budget_refused", message)   final, a generation that ran out of device
                                  memory on a model loaded with a max_vram budget

A generation's ``ok`` value carries ``"facts"``: the load facts (``vae_decoder_ch``,
``wan_vae_conv``, ``dit_hidden``, ``dit_heads``, ``dit_patch``, ``desc``) as the
library's build log of that generation reported them.

A native abort produces no reply; the parent sees the dead process.
"""

from __future__ import annotations

import ctypes
import io
import os
import queue as _queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, TextIO

from localm import typedtext

_FAULT_ENV = "LOCALM_SDCPP_FAULT_FOR_TEST"

_PROGRESS_MIN_INTERVAL = 0.5

_PREVIEW_MAX_SIDE = 256
_PREVIEW_TARGET_COUNT = 8

_HOST_VIS_VAR = "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"
_HOST_VIS_OPT_OUT = frozenset({"0", "false", "off", "no", ""})


def native_output_path(crash_trace_path) -> Optional[str]:
    """Where the worker writes the native load output (``_off_the_console``)
    outside debug mode: beside its crash trace, so the parent can read it when the
    worker dies in the load. None without a crash trace path."""
    return f"{crash_trace_path}.native.log" if crash_trace_path else None




class _State:
    native_path: Optional[str] = None
    lib: Optional[ctypes.CDLL] = None
    ctx: Optional[int] = None
    crash_fh: Optional[TextIO] = None
    generating = False
    upscaling = False
    sampled = False
    vae_phase: Optional[str] = None
    previewing = False
    redact: tuple = ()
    progress_cb: Any = None
    preview_failed = False
    paths: tuple = ()
    budgeted = False
    model_desc = ""
    last_errors: list = []
    last_progress = 0.0
    vae_decoder_ch: Optional[int] = None
    wan_vae_conv: Optional[str] = None
    dit_hidden: Optional[int] = None
    dit_patch: Optional[int] = None
    flash_auto_by_name: dict = {}
    header_facts: dict = {}
    ctx_fields: dict = {}
    compute_names: tuple = ()
    dit_heads: Optional[int] = None


class _BudgetRefused(RuntimeError):
    """The runtime ran out of device memory running a model loaded with a max_vram budget."""


def _simulate_fault(mode: str) -> None:
    if mode == "hang":
        while True:
            time.sleep(3600)
    if mode == "exit":
        os._exit(134)
    os.abort()


def _arm_crash_trace(path) -> None:
    """Point faulthandler at *path* so a native fault leaves a trace."""
    if path is None:
        return
    import faulthandler
    from localm.debuglog import fault_trace_all_threads, logger
    try:
        fh = open(path, "w", encoding="utf-8")
        _State.crash_fh = fh
        faulthandler.enable(file=fh, all_threads=fault_trace_all_threads())
    except Exception as e:  # noqa: BLE001
        logger.warning("sd.cpp worker: could not arm the native-fault trace (%s: %s)",
                       type(e).__name__, e)


def _prepare_environment(runtime_dir: Path) -> None:
    """Environment the native runtime reads at initialisation: on a Windows
    Vulkan build, keep weights in dedicated VRAM unless the user opted out
    (ggml switches on the variable's presence, so an opt-out value removes it); hides unfit cards."""
    from localm.card_code import hide_unfit_cards
    from localm.media.sdcpp.runtime import card_engine
    hide_unfit_cards(card_engine(runtime_dir))
    if sys.platform != "win32":
        return
    if not (runtime_dir / "ggml-vulkan.dll").exists():
        return
    raw = os.environ.get(_HOST_VIS_VAR)
    if raw is None:
        os.environ[_HOST_VIS_VAR] = "1"
    elif raw.strip().lower() in _HOST_VIS_OPT_OUT:
        os.environ.pop(_HOST_VIS_VAR, None)


def _use_c_ctype_locale() -> None:
    """On Windows, set this process's C runtime LC_CTYPE to "C", so the byte-wise
    tolower in stable-diffusion.cpp's CLIP tokenizer leaves UTF-8 prompt bytes
    unchanged. Other platforms are left as they are.
    See test_the_worker_keeps_utf8_prompt_bytes_through_tolower."""
    if sys.platform != "win32":
        return
    import locale
    locale.setlocale(locale.LC_CTYPE, "C")


def _set_rocblas_tensile(extra_dirs) -> None:
    if os.environ.get("ROCBLAS_TENSILE_LIBPATH"):
        return
    for d in extra_dirs or []:
        lib = Path(d) / "rocblas" / "library"
        if lib.is_dir():
            os.environ["ROCBLAS_TENSILE_LIBPATH"] = str(lib)
            return


_MODEL_DESC_RE = re.compile(r"\AWan\d\.[\dx]-[A-Za-z0-9.]+-[A-Za-z0-9.]+\Z")

_KL_DECODER_CH_RE = re.compile(r"\bvae decoder: ch = (\d+)")
_WAN_VAE_CONV_RE = re.compile(r"\bWan VAE convolution type: (2D|3D)\b")
_FLASH_AUTO_RE = re.compile(r"\bflash attention auto: (\S+) -> (on|off)\b")
_FLUX_SHAPE_RE = re.compile(
    r"\bflux: .*\bhidden_size = (\d+), num_heads = (\d+)")
_MMDIT_SHAPE_RE = re.compile(r"\bmmdit: num_layers = (\d+),.*\bhidden_size = (\d+)")
_HUNYUAN_SHAPE_RE = re.compile(
    r"\bhunyuan video: .*\bhidden_size = (\d+),.*\bpatch_size = \d+x(\d+)x\d+")

# The library's log lines that quote the prompt or a part of it, to the line's end.
_PROMPT_LINE_RE = re.compile(
    r"(?s)(split prompt |parse |embedding already read in: |embedding (?=')"
    r"|Executing DGL program:)(.*)")
_SPLIT_COUNT_RE = re.compile(r'" (to \d+ tokens) \[')
_EMBEDDING_OUTCOME_RE = re.compile(r"' (failed|applied|has [^']*)\Z")


def _without_prompt_line(m: re.Match) -> str:
    """The replacement for a ``_PROMPT_LINE_RE`` match: the line's own words with
    ``<prompt>`` for what it quotes."""
    head, rest = m.group(1), m.group(2)
    if head == "split prompt ":
        count = _SPLIT_COUNT_RE.search(rest)
        return f'{head}"<prompt>"' + (f" {count.group(1)}" if count else "")
    if head == "parse ":
        return f"{head}'<prompt>'"
    if head == "embedding ":
        outcome = _EMBEDDING_OUTCOME_RE.search(rest.split(":", 1)[0].rstrip())
        return f"{head}'<prompt>'" + (f" {outcome.group(1)}" if outcome else "")
    return f"{head} <prompt>"


# Load facts read from the model files (``modelfacts``) that the library's own
# build log reports again during a generation: fact -> state attribute.
_LOGGED_FACTS = ("vae_decoder_ch", "wan_vae_conv", "dit_hidden", "dit_heads", "dit_patch")


def _redacted(text: str) -> str:
    """*text* with the prompt replaced by ``<prompt>``, also in the forms the
    library quotes it in (``_PROMPT_LINE_RE``), and every loaded model path
    reduced to its file name."""
    text = _PROMPT_LINE_RE.sub(_without_prompt_line, text)
    for secret in _State.redact:
        if secret:
            text = text.replace(secret, "<prompt>")
    for path in _State.paths:
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        for spelling in {path, path.replace("\\", "/"), path.replace("/", "\\")}:
            text = text.replace(spelling, name)
    return text


def preview_interval(steps: int) -> int:
    """Denoiser steps between previews: about ``_PREVIEW_TARGET_COUNT`` per
    sampling pass, at least every step."""
    return max(1, -(-int(steps) // _PREVIEW_TARGET_COUNT))


def preview_png(width: int, height: int, channel: int, data: bytes) -> bytes:
    """*data* (interleaved 8-bit pixels) as a PNG no larger than
    ``_PREVIEW_MAX_SIDE`` on a side, aspect ratio kept."""
    from PIL import Image
    mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(channel)
    if mode is None:
        raise ValueError(f"a preview with {channel} channels")
    im = Image.frombytes(mode, (width, height), data)
    im.thumbnail((_PREVIEW_MAX_SIDE, _PREVIEW_MAX_SIDE), Image.Resampling.BILINEAR)
    out = io.BytesIO()
    im.save(out, format="PNG", compress_level=1)
    return out.getvalue()


_STAGE_PHASES = {"sampling": "sampling", "loading": "loading", "vae_decode": "decoding",
                 "audio_decode": "decoding", "vae_encode": "encoding"}


def progress_phase(stage: str) -> Optional[str]:
    """The phase the worker reports for a library progress event of *stage*:
    ``sampling`` and ``loading`` as they are, ``vae_decode`` and
    ``audio_decode`` as ``decoding``, ``vae_encode`` as ``encoding``; a
    ``tiling`` event as ``upscaling`` during an upscale, else as the phase of
    the VAE pass it tiles (``_State.vae_phase``, the last ``vae_encode`` or
    ``vae_decode`` event), else ``decoding`` once the request has sampled and
    ``encoding`` before. None for a stage the worker does not report."""
    phase = _STAGE_PHASES.get(stage)
    if phase is not None:
        if stage.startswith("vae_"):
            _State.vae_phase = phase
        return phase
    if stage == "tiling":
        if _State.upscaling:
            return "upscaling"
        if _State.vae_phase is not None:
            return _State.vae_phase
        return "decoding" if _State.sampled else "encoding"
    return None


def _send_preview(lib, frames, completed: int, total: int, resp_q) -> None:
    """Send the middle frame of preview *frames* (``sd_progress_frames_t``) as a
    ``("preview", ...)`` event. A frame that cannot be made is logged once per
    request."""
    from . import _binding as b
    try:
        count = int(frames.frame_count)
        if count < 1 or not frames.frames:
            return
        img = b.tensor_image(lib, frames.frames[count // 2])
        if img is None:
            return
        png = preview_png(img["width"], img["height"], img["channel"], img["data"])
        resp_q.put(("preview", {"step": abs(int(completed)), "steps": int(total),
                                "width": img["width"], "height": img["height"], "png": png}))
    except Exception as e:  # noqa: BLE001
        if not _State.preview_failed:
            _State.preview_failed = True
            from localm.debuglog import logger
            logger.warning("sd.cpp worker: a live preview frame could not be made "
                           "(%s: %s); further failures are not logged",
                           type(e).__name__, e)


def _make_callbacks(resp_q):
    """The log and progress callbacks of the library. In debug mode
    (``debuglog.log_file_path``) every library log line below WARN is also written
    to the debug log, with the prompt and model paths redacted (``_redacted``).
    The progress callback reports ``("progress", {"phase", "step", "steps",
    "secs"})`` (``progress_phase``) and, while a preview is armed, the sampling
    event's preview frame (``_send_preview``)."""
    from localm.debuglog import log_file_path

    from . import _binding as b
    debug_lines = log_file_path() is not None

    def _log(level, text, _data):
        try:
            msg = (text or b"").decode("utf-8", "replace").strip()
        except Exception:
            return
        if not msg:
            return
        if debug_lines and level < b.SD_LOG_WARN:
            from localm.debuglog import logger
            logger.debug("sd.cpp: %s", _redacted(msg))
        ch = _KL_DECODER_CH_RE.search(msg)
        if ch:
            _State.vae_decoder_ch = int(ch.group(1))
        wan = _WAN_VAE_CONV_RE.search(msg)
        if wan:
            _State.wan_vae_conv = wan.group(1)
        flash = _FLASH_AUTO_RE.search(msg)
        if flash:
            _State.flash_auto_by_name = {**_State.flash_auto_by_name,
                                         flash.group(1).lower(): flash.group(2) == "on"}
        flux = _FLUX_SHAPE_RE.search(msg)
        if flux:
            _State.dit_hidden, _State.dit_heads = int(flux.group(1)), int(flux.group(2))
        mmdit = _MMDIT_SHAPE_RE.search(msg)
        if mmdit:
            _State.dit_heads, _State.dit_hidden = int(mmdit.group(1)), int(mmdit.group(2))
        hunyuan = _HUNYUAN_SHAPE_RE.search(msg)
        if hunyuan:
            _State.dit_hidden, _State.dit_patch = int(hunyuan.group(1)), int(hunyuan.group(2))
        head = msg.split(" --- ", 1)[0].strip()
        if _MODEL_DESC_RE.match(head):
            _State.model_desc = head
        if level >= b.SD_LOG_WARN:
            msg = _redacted(msg)
            if level >= b.SD_LOG_ERROR:
                _State.last_errors = (_State.last_errors + [msg])[-5:]
            try:
                resp_q.put(("log", int(level), msg))
            except Exception:
                pass

    def _progress(event, _data):
        try:
            ev = event.contents
            stage = (ev.stage or b"").decode("utf-8", "replace")
            phase = progress_phase(stage)
            if phase is None:
                return
            step, steps, secs = int(ev.completed), int(ev.total), 0.0
            if stage == "sampling":
                _State.sampled = True
                _State.vae_phase = None
                if ev.stage_data:
                    sp = ctypes.cast(ev.stage_data,
                                     ctypes.POINTER(b.sd_sampling_progress_t)).contents
                    secs = float(sp.step_seconds)
                    if _State.previewing and _State.generating and _State.lib is not None:
                        _send_preview(_State.lib, sp.denoised, step, steps, resp_q)
            now = time.monotonic()
            if step not in (0, 1, steps) and now - _State.last_progress < _PROGRESS_MIN_INTERVAL:
                return
            _State.last_progress = now
            resp_q.put(("progress", {"phase": phase, "step": step, "steps": steps,
                                     "secs": secs}))
        except Exception:
            pass

    return b.SD_LOG_CB(_log), b.SD_PROGRESS_CB(_progress)


def _progress_options(preview_steps: Optional[int]):
    """``sd_progress_options_t`` with the console progress off and, for
    *preview_steps* sampling steps, a denoised projection preview every
    ``preview_interval(preview_steps)`` steps; no preview when None."""
    from . import _binding as b
    opts = b.sd_progress_options_t()
    opts.console_progress = False
    if preview_steps:
        opts.preview.mode = b.PREVIEW_PROJ
        opts.preview.interval = preview_interval(preview_steps)
        opts.preview.denoised = True
        opts.preview.noisy = False
    return opts


def _register_progress(lib, ctx, preview_steps: Optional[int] = None) -> bool:
    """Register the worker's progress callback on *ctx*, with previews for
    *preview_steps* sampling steps when given. True when the library accepted
    it; a refusal is logged."""
    from . import _binding as b
    opts = _progress_options(preview_steps)
    status = lib.sd_ctx_set_progress_callback(ctx, _State.progress_cb, None, ctypes.byref(opts))
    if status != b.SD_STATUS_OK:
        from localm.debuglog import logger
        logger.warning("sd.cpp worker: the runtime refused the progress callback "
                       "(status %s: %s)", status, b.last_error(lib))
        return False
    return True


def _arm_preview(lib, ctx, payload, steps: int) -> bool:
    """Ask the library for in-progress frames every ``preview_interval(steps)``
    denoiser steps when the request sets ``"preview"``. True when armed."""
    if not payload.get("preview") or _State.progress_cb is None:
        return False
    _State.preview_failed = False
    _State.previewing = _register_progress(lib, ctx, max(1, int(steps)))
    return _State.previewing


def _disarm_preview(lib, ctx) -> None:
    _State.previewing = False
    _register_progress(lib, ctx)


_CANCEL_RESEND_SECONDS = 0.05


def _cancel_watcher(cancel_event) -> None:
    """Forward a parent cancel request to the running generation: while the
    parent's cancel event is set, cancel the generation every
    ``_CANCEL_RESEND_SECONDS``. The library ignores a cancel that arrives before
    its run has started executing, so the request is sent again until the parent
    clears the event."""
    from . import _binding as b
    while True:
        cancel_event.wait()
        while cancel_event.is_set():
            lib, ctx = _State.lib, _State.ctx
            if lib is not None and ctx is not None and _State.generating:
                try:
                    lib.sd_cancel_generation(ctx, b.SD_CANCEL_ALL)
                except Exception:
                    pass
            time.sleep(_CANCEL_RESEND_SECONDS)


def _load_lib(payload):
    from . import _binding as b
    runtime_dir = Path(payload["runtime_dir"])
    extra = [Path(d) for d in payload.get("extra_dirs") or []]
    from localm import card_use
    card_use.enter(payload.get("cards"))
    _prepare_environment(runtime_dir)
    _set_rocblas_tensile(extra)
    try:
        return b.load_library(runtime_dir, extra)
    except OSError as e:
        from localm import vc_runtime
        clause = vc_runtime.missing_clause(
            [*sorted(runtime_dir.glob("ggml*.dll")), runtime_dir / b.lib_filename()],
            [runtime_dir, *extra])
        if clause and "Visual C++" in clause:
            raise RuntimeError(
                f"could not load the stable-diffusion.cpp runtime from {runtime_dir}: "
                f"{clause} ({e}). {vc_runtime.install_hint()}") from e
        raise RuntimeError(
            f"could not load the stable-diffusion.cpp runtime from {runtime_dir} "
            f"({clause + '; ' if clause else ''}{e}). "
            "Reinstall it with 'localm setup-sdcpp --force', or pick another runtime "
            "backend ('localm setup-sdcpp --backend vulkan').") from e


def _error_with_native(message: str, detail: str = "") -> str:
    """*message* with the library's *detail* (``sd_get_last_error``) and the
    last ERROR lines it logged, each redacted."""
    parts = [_redacted(detail)] if detail else []
    parts += [e for e in _State.last_errors[-3:] if e not in parts]
    return f"{message}: {' | '.join(parts)}" if parts else message


def _reset_generation_state() -> None:
    _State.last_errors = []
    _State.sampled = False
    _State.vae_phase = None


def _generation_failed(message: str, status: int, detail: str) -> Exception:
    """The exception for a generation that returned *status*: :class:`_BudgetRefused`
    for ``SD_STATUS_OUT_OF_MEMORY`` on a model loaded with a ``max_vram`` budget,
    else ``RuntimeError``."""
    from . import _binding as b
    text = _error_with_native(message, detail)
    if status == b.SD_STATUS_OUT_OF_MEMORY and _State.budgeted:
        return _BudgetRefused(text)
    return RuntimeError(text)


def _off_the_console(fn, payload):
    """``fn(payload)`` with what native code prints on stdout and stderr kept
    off the console: the ggml device and ``load_backend:`` lines a runtime
    prints while it loads and registers its backends. The captured text goes to
    the debug log in debug mode (``native_stdio.capture_native_stdio``); when *fn*
    raises, its tail is added to the error."""
    from localm.native_stdio import capture_native_stdio
    with capture_native_stdio(keep_path=_State.native_path) as captured:
        try:
            return fn(payload)
        except Exception as e:
            detail = captured.tail()
            if detail:
                extra = f"\n\nCaptured native output:\n{detail}"
                e.args = ((f"{e.args[0]}{extra}",) + tuple(e.args[1:])
                          if e.args else (extra,))
            raise


def _do_probe(payload):
    from . import _binding as b
    lib = _State.lib or _load_lib(payload)
    _State.lib = lib
    info = (lib.sd_get_system_info() or b"").decode("utf-8", "replace")
    return {"commit": (lib.sd_commit() or b"").decode("utf-8", "replace"),
            "devices": b.list_devices(lib), "system_info": info}


_CTX_STRING_FIELDS = ("model_path", "clip_l_path", "clip_g_path", "clip_vision_path",
                      "t5xxl_path", "llm_path", "llm_vision_path", "diffusion_model_path",
                      "high_noise_diffusion_model_path", "vae_path", "taesd_path",
                      "control_net_path", "backend", "params_backend", "max_vram", "tokenizer",
                      "flash_attn_mode")
_CTX_BOOL_FIELDS = ("flash_attn", "diffusion_flash_attn", "enable_mmap", "vae_conv_direct",
                    "force_sdxl_vae_conv_scale",
                    "diffusion_conv_direct", "auto_fit", "batched_cfg")


def _free_ctx(lib) -> None:
    if _State.ctx is not None:
        lib.sd_ctx_free(_State.ctx)
        _State.ctx = None


def _do_load(payload):
    """Create the generation context for the model set ``payload["ctx"]`` and
    probe it. The library reads the model files' metadata here and their
    weights at the first generation; the planning facts come from the files'
    tensor headers (``modelfacts.load_facts``). Raises ``RuntimeError`` when
    the library refuses the options or cannot read the model."""
    from . import _binding as b
    from . import modelfacts
    lib = _State.lib or _load_lib(payload)
    _State.lib = lib
    if not b.list_devices(lib):
        raise RuntimeError(
            f"the stable-diffusion.cpp runtime at {payload.get('runtime_dir')} loaded "
            "but reports no compute device, so nothing can run on it. Reinstall it "
            "with 'localm setup-sdcpp --force', or pick another runtime backend "
            "('localm setup-sdcpp --backend vulkan').")
    _free_ctx(lib)
    ctx_fields = dict(payload.get("ctx") or {})
    _State.last_errors = []
    _State.model_desc = ""
    _State.flash_auto_by_name = {}
    _State.budgeted = bool(ctx_fields.get("max_vram"))
    _State.ctx_fields = ctx_fields
    _State.paths = tuple(str(v) for k, v in ctx_fields.items()
                         if k.endswith("_path") and isinstance(v, str) and v) + tuple(
        str(path) for _name, path in (ctx_fields.get("embeddings") or ()))
    out = ctypes.c_void_p()
    with b.Options(lib, b.CTX) as opts:
        for name in _CTX_STRING_FIELDS:
            if ctx_fields.get(name):
                opts.set(name, str(ctx_fields[name]))
        for name in _CTX_BOOL_FIELDS:
            if ctx_fields.get(name) is not None:
                opts.set(name, bool(ctx_fields[name]))
        if ctx_fields.get("n_threads"):
            opts.set("n_threads", int(ctx_fields["n_threads"]))
        if ctx_fields.get("embeddings"):
            opts.set("embeddings", [(str(n), str(p)) for n, p in ctx_fields["embeddings"]])
        status = lib.sd_ctx_create(opts.ptr, ctypes.byref(out))
        detail = b.last_error(lib)
    if status != b.SD_STATUS_OK or not out.value:
        raise RuntimeError(_error_with_native("stable-diffusion.cpp could not load the model",
                                              detail))
    _State.ctx = ctx = out.value
    version = (lib.sd_get_model_version_name(ctx) or b"").decode("utf-8", "replace")
    detail = b.last_error(lib)
    image = bool(lib.sd_ctx_supports_image_generation(ctx))
    video = bool(lib.sd_ctx_supports_video_generation(ctx))
    if version in ("", "Unknown") and not image and not video:
        _free_ctx(lib)
        raise RuntimeError(_error_with_native(
            "stable-diffusion.cpp could not read the model", detail))
    _register_progress(lib, ctx)
    facts = modelfacts.load_facts(ctx_fields, version)
    for name in _LOGGED_FACTS:
        setattr(_State, name, facts[name])
    _State.model_desc = facts["desc"]
    _State.header_facts = dict(facts)
    devices = _compute_devices(lib, payload.get("runtime_dir"))
    names = [str(d["name"]) for d in devices]
    _State.compute_names = tuple(names)
    return {
        "version": version,
        "desc": _State.model_desc,
        "image": image,
        "video": video,
        "devices": b.list_devices(lib),
        **{name: facts[name] for name in _LOGGED_FACTS},
        "flash_attn": _module_flash(ctx_fields, "diffusion", names),
        "controlnet_flash_attn": (_module_flash(ctx_fields, "controlnet", names)
                                  if ctx_fields.get("control_net_path") else None),
        "compute_devices": devices,
        "max_tensor_bytes": _max_tensor_bytes(lib, payload.get("runtime_dir")),
    }


def _logged_facts() -> dict:
    """The load facts as the library's build log of the last generation
    reported them (``_LOGGED_FACTS`` and ``desc``), and the flash attention
    state of the diffusion model and ControlNet (``_module_flash`` on the
    library's logged decision, None while it has not decided)."""
    ctx_fields, names = _State.ctx_fields, list(_State.compute_names)
    return {**{name: getattr(_State, name) for name in _LOGGED_FACTS},
            "desc": _State.model_desc,
            "flash_attn": _module_flash(ctx_fields, "diffusion", names or None),
            "controlnet_flash_attn": (_module_flash(ctx_fields, "controlnet", names or None)
                                      if ctx_fields.get("control_net_path") else None)}


_MODULE_ALIASES = {"diffusion": {"diffusion", "model", "unet", "dit"},
                   "controlnet": {"controlnet", "control"}}


def _module_flash(ctx_fields: dict, module: str,
                  devices: Optional[list] = None) -> Optional[bool]:
    """Whether the loaded *module* (``"diffusion"`` or ``"controlnet"``) runs
    flash attention: its ``on|off`` part of *ctx_fields*' ``flash_attn_mode``
    (else the mode's ``on|off`` default), else, with no mode, True for the
    ``flash_attn`` flag, and with ``diffusion_flash_attn`` True for the
    diffusion model and False for any other module, else the library's own
    decision from its build log (``_auto_flash``) for compute *devices*; None
    when that was not logged."""
    mode = str(ctx_fields.get("flash_attn_mode") or "").strip()
    default = None
    for part in mode.split(","):
        key, sep, value = part.strip().partition("=")
        if not sep:
            default = key.strip().lower()
            continue
        name = key.strip().lower().replace("-", "").replace("_", "")
        if name in _MODULE_ALIASES[module] and value.strip() in ("on", "off"):
            return value.strip() == "on"
    if default in ("on", "off"):
        return default == "on"
    if not mode:
        if ctx_fields.get("flash_attn"):
            return True
        if ctx_fields.get("diffusion_flash_attn"):
            return module == "diffusion"
    return _auto_flash(module, devices)


def _auto_flash(module: str, devices: Optional[list]) -> Optional[bool]:
    """The library's logged flash attention decision for *module* computed on
    ggml *devices* (names): off when it logged that the module's devices
    disagree, else on only when every device's probe said on; without
    *devices*, the decision every logged probe agrees on. None when a needed
    probe was not logged or the probes disagree."""
    by_name = _State.flash_auto_by_name
    if by_name.get(module) is False:
        return False
    names = [str(n).lower() for n in devices or ()]
    if names:
        known = [by_name.get(n) for n in names]
        return None if None in known else all(known)
    seen = {v for k, v in by_name.items() if k not in _MODULE_ALIASES}
    return seen.pop() if len(seen) == 1 else None


def _compute_devices(lib, runtime_dir) -> list[dict]:
    """The ggml devices (``_binding.device_props`` entries) the library
    computes the diffusion model on when no backend is set:
    ``_binding.default_device``. A device missing from the props gets only its
    name. Empty when none is known or the probe fails; a probe error is
    logged."""
    from . import _binding as b
    try:
        props = b.device_props(lib, Path(runtime_dir)) if runtime_dir is not None else []
        names: list = []
        if runtime_dir is not None:
            device = b.default_device(lib, Path(runtime_dir))
            names = [device] if device else []
    except Exception as e:  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("sd.cpp worker: the compute device probe failed (%s: %s)",
                       type(e).__name__, e)
        return []
    by_name = {str(p["name"]).lower(): p for p in props}
    return [dict(by_name.get(n.lower()) or {"name": n, "description": "",
                                            "type": "cpu" if n.lower() == "cpu" else None,
                                            "device_id": None})
            for n in names or []]


def _max_tensor_bytes(lib, runtime_dir) -> Optional[int]:
    """The smallest ``_binding.max_tensor_bytes`` over the runtime's non-CPU
    devices, or None when there is none or a device cannot be probed. A probe
    error is logged and gives None."""
    from . import _binding as b
    if runtime_dir is None:
        return None
    try:
        limits = [b.max_tensor_bytes(lib, Path(runtime_dir), name)
                  for name, _desc in b.list_devices(lib) if name.upper() != "CPU"]
    except Exception as e:  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("sd.cpp worker: the device tensor-size probe failed (%s: %s)",
                       type(e).__name__, e)
        return None
    known = [n for n in limits if n is not None]
    if not limits or len(known) != len(limits):
        return None
    return min(known)


def _do_attention_rate(payload) -> Optional[float]:
    """The slowest ``_binding.attention_rate`` over the payload's ``devices``
    (the model's compute devices), else of the device the library runs a model
    on by default (``_binding.default_device``), else over the loaded runtime's
    non-CPU devices, in floating point operations per second. CPU devices are
    skipped. None when a device could not be measured. Requires a loaded
    runtime."""
    from . import _binding as b
    lib = _State.lib
    if lib is None:
        raise RuntimeError("no stable-diffusion.cpp runtime is loaded")
    runtime_dir = Path(payload["runtime_dir"])
    names = [str(n) for n in payload.get("devices") or () if str(n).upper() != "CPU"]
    if not names:
        device = b.default_device(lib, runtime_dir)
        names = [device] if device else [name for name, _desc in b.list_devices(lib)
                                         if name.upper() != "CPU"]
    head_dim = int(payload.get("head_dim") or b._ATTENTION_PROBE_HEAD_DIM)
    rates = [b.attention_rate(lib, runtime_dir, name, head_dim) for name in names]
    known = [r for r in rates if r is not None]
    if not rates or len(known) != len(rates):
        return None
    return min(known)


def _checked_facts() -> dict:
    """The load facts after a generation: the library's build log values where
    it logged them, else the header values. A logged value that differs from
    the header value is logged as a warning."""
    logged = _logged_facts()
    differ = {k: (_State.header_facts.get(k), v) for k, v in logged.items()
              if v not in (None, "") and _State.header_facts.get(k) not in (None, "")
              and _State.header_facts.get(k) != v}
    if differ:
        from localm.debuglog import logger
        logger.warning("sd.cpp worker: the model facts read from the files differ from the "
                       "runtime's build log (file, log): %s", differ)
    return logged


def _image_options(b, lib, ctx, opts, payload, tensors: list) -> None:
    """Fill image generation options *opts* from *payload*. Every tensor it
    creates is appended to *tensors* for the caller to free."""
    if payload.get("steps"):
        opts.set("sample.steps", int(payload["steps"]))
    if payload.get("cfg_scale") is not None:
        opts.set("sample.guidance.txt_cfg", float(payload["cfg_scale"]))
    if payload.get("guidance") is not None:
        opts.set("sample.guidance.distilled_guidance", float(payload["guidance"]))
    if payload.get("clip_skip") is not None:
        opts.set("clip_skip", int(payload["clip_skip"]))
    hires = payload.get("hires")
    if hires:
        opts.set("hires.enabled", True)
        opts.set("hires.upscaler", str(hires["upscaler"]))
        if hires.get("model_path"):
            opts.set("hires.model_path", str(hires["model_path"]))
            if str(hires["model_path"]) not in _State.paths:
                _State.paths = _State.paths + (str(hires["model_path"]),)
        if hires.get("scale") is not None:
            opts.set("hires.scale", float(hires["scale"]))
        if hires.get("steps") is not None:
            opts.set("hires.steps", int(hires["steps"]))
        if hires.get("denoising_strength") is not None:
            opts.set("hires.denoising_strength", float(hires["denoising_strength"]))
        if hires.get("tile_size"):
            opts.set("hires.upscale_tile_size", int(hires["tile_size"]))
    if payload.get("mask_image"):
        tensors.append(b.image_tensor(lib, payload["mask_image"], (1,)))
        opts.set("mask_image", tensors[-1])
    refs = payload.get("ref_images") or []
    if refs:
        handles = []
        for ref in refs:
            tensors.append(b.image_tensor(lib, ref, (3,)))
            handles.append(tensors[-1])
        opts.set("ref_images", handles)
    control = payload.get("control_image")
    if control:
        if payload.get("control_canny"):
            control = b.canny(lib, lib.sd_ctx_get_dgl_ctx(ctx), control)
        tensors.append(b.image_tensor(lib, control, (3,)))
        opts.set("control_image", tensors[-1])
        if payload.get("control_strength") is not None:
            opts.set("control_strength", float(payload["control_strength"]))


def _common_options(b, lib, opts, payload, tensors: list) -> tuple:
    """Fill the options image and video generation share from *payload*:
    prompt, size, seed, sampler, scheduler, LoRAs, VAE tiling and init image.
    Returns ``(seed, steps)``."""
    prompt = str(payload.get("prompt") or "")
    negative = str(payload.get("negative_prompt") or "")
    _State.redact = tuple(s for s in (prompt, negative) if len(s) >= 4)
    opts.set("prompt", prompt)
    opts.set("negative_prompt", negative)
    opts.set("width", int(payload["width"]))
    opts.set("height", int(payload["height"]))
    seed = payload.get("seed")
    seed = int(seed) if seed is not None else -1
    opts.set("seed", seed)
    for key, field in (("sample.method", "sample_method"), ("sample.scheduler", "scheduler")):
        if payload.get(field):
            opts.set(key, str(payload[field]))
    loras = payload.get("loras") or []
    if loras:
        opts.set("loras", loras)
        _State.paths = _State.paths + tuple(
            str(x["path"]) for x in loras if str(x["path"]) not in _State.paths)
    tile = payload.get("vae_tile_size")
    if tile:
        opts.set("vae_tiling.enabled", True)
        opts.set("vae_tiling.tile_size_w", int(tile))
        opts.set("vae_tiling.tile_size_h", int(tile))
    return seed, int(payload.get("steps") or _DEFAULT_STEPS)


_DEFAULT_STEPS = 20


def _run_generation(lib, ctx, call, opts, payload, steps: int, cancel_event=None):
    """Run ``call(ctx, opts.ptr, &result)`` (``sd_generate_image`` or
    ``sd_generate_video``) with the cancel state reset and the preview armed
    for *steps*. Returns ``(status, result handle or None, library error text)``;
    ``SD_STATUS_CANCELLED`` without calling the library when *cancel_event* is
    already set."""
    from . import _binding as b
    if cancel_event is not None and cancel_event.is_set():
        return b.SD_STATUS_CANCELLED, None, ""
    result = ctypes.c_void_p()
    lib.sd_cancel_generation(ctx, b.SD_CANCEL_RESET)
    _reset_generation_state()
    previewing = _arm_preview(lib, ctx, payload, steps)
    _State.generating = True
    try:
        status = call(ctx, opts.ptr, ctypes.byref(result))
        detail = b.last_error(lib)
    finally:
        _State.generating = False
        if previewing:
            _disarm_preview(lib, ctx)
    return int(status), result.value, detail


def _do_generate_image(payload, cancel_event):
    """``_generate_image(payload, cancel_event)`` with the prompt redacted from
    the library's lines and error text until its reply is built."""
    try:
        return _generate_image(payload, cancel_event)
    finally:
        _State.redact = ()


def _generate_image(payload, cancel_event):
    from . import _binding as b
    lib, ctx = _State.lib, _State.ctx
    if lib is None or ctx is None:
        raise RuntimeError("no model is loaded in the media worker")
    tensors: list = []
    try:
        with b.Options(lib, b.IMG) as opts:
            seed, steps = _common_options(b, lib, opts, payload, tensors)
            opts.set("batch_count", 1)
            _image_options(b, lib, ctx, opts, payload, tensors)
            init = payload.get("init_image")
            if init:
                tensors.append(b.image_tensor(lib, init))
                opts.set("init_image", tensors[-1])
                if payload.get("strength") is not None:
                    opts.set("strength", float(payload["strength"]))
            status, result, detail = _run_generation(lib, ctx, lib.sd_generate_image, opts,
                                                     payload, steps, cancel_event)
    finally:
        for t in tensors:
            lib.sd_tensor_free(t)
    cancelled = cancel_event.is_set() or status == b.SD_STATUS_CANCELLED
    try:
        if status != b.SD_STATUS_OK or not result:
            if cancelled:
                return "cancelled", "Generation cancelled."
            raise _generation_failed("stable-diffusion.cpp generation failed", status, detail)
        img = (b.tensor_image(lib, lib.sd_result_get_image(result, 0))
               if lib.sd_result_get_image_count(result) >= 1 else None)
        if img is None:
            if cancelled:
                return "cancelled", "Generation cancelled."
            raise RuntimeError(_error_with_native("stable-diffusion.cpp returned no image",
                                                  b.last_error(lib)))
    finally:
        if result:
            lib.sd_result_free(result)
    if cancelled:
        return "cancelled", "Generation cancelled."
    return "ok", {**img, "seed": seed, "facts": _checked_facts()}


def _do_upscale_image(payload):
    """Upscale ``payload["image"]`` with the ESRGAN model ``payload["model_path"]``.
    Loads the library when no job has yet; needs no diffusion model. Returns the
    image as ``{"width", "height", "channel", "data", "scale"}``."""
    from . import _binding as b
    lib = _State.lib or _load_lib(payload)
    _State.lib = lib
    path = str(payload["model_path"])
    scale = int(lib.sd_upscaler_probe_scale(path.encode("utf-8")))
    if scale < 1:
        raise ValueError(f"{Path(path).name} is not an RGB ESRGAN upscaler model")
    img = payload["image"]
    w, h = int(img["width"]), int(img["height"])
    max_side = int(payload.get("max_output_side") or 0)
    if max_side and max(w, h) * scale > max_side:
        raise ValueError(f"upscaling {w}x{h} by {scale}x would make a {w * scale}x{h * scale} "
                         f"image; each side is limited to {max_side} pixels")
    _State.last_errors = []
    _State.sampled = False
    if path not in _State.paths:
        _State.paths = _State.paths + (path,)
    src = b.image_tensor(lib, img)
    upscaler = ctypes.c_void_p()
    result = ctypes.c_void_p()
    try:
        with b.Options(lib, b.UPSCALER) as load:
            load.set("model_path", path)
            load.set("tile_size", int(payload.get("tile_size") or 128))
            status = lib.sd_upscaler_create(load.ptr, ctypes.byref(upscaler))
            detail = b.last_error(lib)
        if status != b.SD_STATUS_OK or not upscaler.value:
            raise RuntimeError(_error_with_native(
                "stable-diffusion.cpp could not load the upscaler", detail))
        if _State.progress_cb is not None:
            registered = lib.sd_upscaler_set_progress_callback(upscaler, _State.progress_cb,
                                                               None, None)
            if registered != b.SD_STATUS_OK:
                from localm.debuglog import logger
                logger.warning("sd.cpp worker: the runtime refused the upscaler progress "
                               "callback (status %s: %s)", registered, b.last_error(lib))
        with b.Options(lib, b.UPSCALE) as opts:
            opts.set("image", src)
            _State.generating = True
            _State.upscaling = True
            try:
                status = lib.sd_upscale(upscaler, opts.ptr, ctypes.byref(result))
                detail = b.last_error(lib)
            finally:
                _State.upscaling = False
                _State.generating = False
    finally:
        lib.sd_tensor_free(src)
        if upscaler.value:
            lib.sd_upscaler_free(upscaler)
    try:
        res = (b.tensor_image(lib, lib.sd_result_get_image(result, 0))
               if status == b.SD_STATUS_OK and result.value
               and lib.sd_result_get_image_count(result) >= 1 else None)
        if res is None:
            raise RuntimeError(_error_with_native("stable-diffusion.cpp upscaling failed",
                                                  detail))
        return {**res, "scale": scale}
    finally:
        if result.value:
            lib.sd_result_free(result)


def _do_generate_video(payload, cancel_event):
    """``_generate_video(payload, cancel_event)`` with the prompt redacted from
    the library's lines and error text until its reply is built."""
    try:
        return _generate_video(payload, cancel_event)
    finally:
        _State.redact = ()


def _generate_video(payload, cancel_event):
    from . import _binding as b
    lib, ctx = _State.lib, _State.ctx
    if lib is None or ctx is None:
        raise RuntimeError("no model is loaded in the media worker")
    tensors: list = []
    fps = int(payload.get("fps") or 16)
    try:
        with b.Options(lib, b.VID) as opts:
            seed, steps = _common_options(b, lib, opts, payload, tensors)
            opts.set("video_frames", int(payload["video_frames"]))
            opts.set("fps", fps)
            high = payload.get("high_noise_steps")
            if high is not None:
                high = int(high)
                if not 0 < high < steps:
                    raise ValueError(f"high_noise_steps {high} is not between 1 and {steps - 1}")
                opts.set("sample.steps", steps - high)
                opts.set("high_noise_sample.steps", high)
            elif payload.get("steps"):
                opts.set("sample.steps", int(payload["steps"]))
            if payload.get("cfg_scale") is not None:
                opts.set("sample.guidance.txt_cfg", float(payload["cfg_scale"]))
            if payload.get("flow_shift") is not None:
                opts.set("sample.flow_shift", float(payload["flow_shift"]))
            if payload.get("moe_boundary") is not None:
                opts.set("moe_boundary", float(payload["moe_boundary"]))
            for field in ("init_image", "end_image"):
                if payload.get(field):
                    try:
                        tensors.append(b.image_tensor(lib, payload[field]))
                    except ValueError as e:
                        raise ValueError(
                            f"{field.replace('_', ' ')} buffer does not match its size") from e
                    opts.set(field, tensors[-1])
            status, result, detail = _run_generation(lib, ctx, lib.sd_generate_video, opts,
                                                     payload, steps, cancel_event)
    finally:
        for t in tensors:
            lib.sd_tensor_free(t)
    cancelled = cancel_event.is_set() or status == b.SD_STATUS_CANCELLED
    try:
        count = int(lib.sd_result_get_image_count(result)) if result else 0
        if status != b.SD_STATUS_OK or count < 1:
            if cancelled:
                return "cancelled", "Generation cancelled."
            raise _generation_failed("stable-diffusion.cpp video generation failed",
                                     status, detail)
        out_frames, shape = [], None
        for i in range(count):
            img = b.tensor_image(lib, lib.sd_result_get_image(result, i))
            if img is None or (shape is not None
                               and (img["width"], img["height"], img["channel"]) != shape):
                raise RuntimeError("stable-diffusion.cpp returned an incomplete frame")
            shape = (img["width"], img["height"], img["channel"])
            out_frames.append(img["data"])
        out_audio = None
        audio = lib.sd_result_get_audio(result)
        if audio and audio.contents.data:
            samples = b.tensor_samples(lib, audio.contents.data)
            if samples is not None:
                channels, n, data = samples
                out_audio = {"sample_rate": int(audio.contents.sample_rate),
                             "channels": channels, "sample_count": n, "data": data}
        w, h, c = shape or (0, 0, 0)
        video = {"width": w, "height": h, "channel": c, "frames": out_frames,
                 "fps": int(lib.sd_result_get_fps(result)) or fps, "audio": out_audio,
                 "seed": seed, "facts": _checked_facts()}
    finally:
        if result:
            lib.sd_result_free(result)
    if cancelled:
        return "cancelled", "Generation cancelled."
    return "ok", video


def worker_main(req_q, resp_q, cancel_event, crash_trace_path=None) -> None:
    """Child entry point: serve commands until "shutdown" or a closed queue."""
    _arm_crash_trace(crash_trace_path)
    _State.native_path = native_output_path(crash_trace_path)
    from localm.debuglog import attach_child_logging
    attach_child_logging()
    from localm._mp_spawn import (ignore_interrupt_signals, install_parent_death_watchdog,
                                   suppress_native_error_dialogs)
    from localm._mp_spawn import prepare_localm_process
    prepare_localm_process("image worker")
    install_parent_death_watchdog()
    ignore_interrupt_signals()
    suppress_native_error_dialogs()
    _use_c_ctype_locale()

    log_cb, _State.progress_cb = _make_callbacks(resp_q)
    callbacks_set = False
    threading.Thread(target=_cancel_watcher, args=(cancel_event,),
                     name="localm-sdcpp-cancel", daemon=True).start()

    while True:
        try:
            cmd = req_q.get()
        except (EOFError, OSError, _queue.Empty):
            return
        if cmd is None:
            return
        name, payload = cmd[0], (cmd[1] if len(cmd) > 1 else None)
        typedtext.hand_command(cmd)
        fault = os.environ.get(_FAULT_ENV)
        if fault and name != "shutdown":
            _simulate_fault(fault)
        if name == "shutdown":
            if _State.lib is not None:
                _free_ctx(_State.lib)
            return
        try:
            if name in ("probe", "load", "upscale_image") and not callbacks_set:
                lib = _State.lib or _off_the_console(_load_lib, payload)
                _State.lib = lib
                lib.sd_set_log_callback(log_cb, None, False)
                callbacks_set = True
            if name == "probe":
                resp_q.put(("ok", _off_the_console(_do_probe, payload)))
            elif name == "load":
                resp_q.put(("ok", _do_load(payload)))
            elif name == "upscale_image":
                resp_q.put(("ok", _do_upscale_image(payload)))
            elif name == "attention_rate":
                resp_q.put(("ok", _do_attention_rate(payload)))
            elif name == "generate_image":
                kind, value = _do_generate_image(payload, cancel_event)
                resp_q.put((kind, value))
            elif name == "generate_video":
                kind, value = _do_generate_video(payload, cancel_event)
                resp_q.put((kind, value))
            else:
                resp_q.put(("error", f"unknown sd.cpp worker command: {name!r}"))
        except _BudgetRefused as e:
            resp_q.put(("budget_refused", str(e)))
        except Exception as e:  # noqa: BLE001
            resp_q.put(("error", f"{type(e).__name__}: {e}" if not str(e) else str(e)))
