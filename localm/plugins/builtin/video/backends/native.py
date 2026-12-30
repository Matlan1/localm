# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native video backend: stable-diffusion.cpp video models (Wan2.1/2.2 and
others it supports) in the shared sd.cpp worker, written to MP4 with PyAV.

Exposes the media backend seam (``ensure_available`` / ``free_vram`` /
``generate``). The worker is the process-wide one in
``localm.media.sdcpp.shared``, also used by the native image backend; a job
that needs a different model set replaces the loaded one.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from localm.media.sdcpp import attention
from localm.media.sdcpp import budget as sd_budget
from localm.media.sdcpp import families, gpureset, pairing, sampling
from localm.media.sdcpp import runtime as sd_runtime
from localm.media.sdcpp import shared, vaetile
from localm.media.sdcpp.logrelay import RecoveredWarnings
from localm.media.sdcpp.files import ModelFileError as _ModelError
from localm.media.sdcpp.files import display_name, registered_file, resolve_model_file
from localm.media.sdcpp.runner import SdCancelled, SdWorkerError

COMPUTE_ALLOWANCE_BYTES = 4 * 1024 ** 3

SUPPORTS_STEPS = True
SUPPORTS_JOB_OPTIONS = True
EMBEDS_OUTPUT_METADATA = True

MIN_SIDE = 64
MAX_SIDE = 1920
MAX_FRAMES = 241
# The frame rate for a model whose own is not known.
UNKNOWN_MODEL_FPS = 24
DEFAULT_WIDTH, DEFAULT_HEIGHT = 832, 480
RUNTIME_PLACE = "Settings > Media > Video > Native runtime"


@dataclass(frozen=True)
class RecommendedPart:
    """One file of a curated model set."""
    role: str
    repo: str
    file: str
    size_bytes: int
    sha256: str
    model_type: str

    @property
    def spec(self) -> str:
        return f"{self.repo}:{self.file}"

    @property
    def filename(self) -> str:
        return self.file.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class RecommendedVideoModel:
    """A curated public video model set the native backend can use as is."""
    name: str
    parts: tuple[RecommendedPart, ...]
    values: families.Defaults
    negative_prompt: str
    start_image: bool = False
    end_image: bool = False


RECOMMENDED_VIDEO_MODELS: tuple[RecommendedVideoModel, ...] = (
    RecommendedVideoModel(
        name="wan2.1-t2v-1.3b",
        parts=(
            RecommendedPart("model", "Comfy-Org/Wan-2.1",
                            "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
                            2_838_303_560,
                            "be531024cd9018cb5b48c40cfbb6a6191645b1c792eb8bf4f8c1c6e10f924dc5",
                            "diffusion-unet"),
            RecommendedPart("vae", "Comfy-Org/Wan-2.1",
                            "split_files/vae/wan_2.1_vae.safetensors", 253_815_318,
                            "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b",
                            "vae"),
            RecommendedPart("t5xxl", "city96/umt5-xxl-encoder-gguf",
                            "umt5-xxl-encoder-Q4_K_M.gguf", 3_655_145_312,
                            "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40",
                            "text-encoder"),
        ),
        values=families.WAN21_SMALL,
        negative_prompt="static, blurry, low quality, watermark, text"),
)

_COMPONENT_FIELDS = (("t5xxl", "t5xxl_path"), ("llm", "llm_path"),
                     ("clip_vision", "clip_vision_path"), ("vae", "vae_path"))
_PART_FIELDS = {"model": "diffusion_model_path", "vae": "vae_path", "t5xxl": "t5xxl_path"}


def _native_block(s: dict) -> dict:
    blk = s.get("native")
    return blk if isinstance(blk, dict) else {}


def _say(on_progress) -> Callable[[str], None]:
    def say(text: str) -> None:
        if on_progress is not None:
            try:
                on_progress(text)
            except Exception:
                pass
    return say


def _resolve_file(value: str, what: str) -> Path:
    """The file a native video model setting names (``resolve_model_file``)."""
    return resolve_model_file(value, f"video {what}")


def missing_parts(rec: RecommendedVideoModel, blk: Optional[dict] = None) -> list[RecommendedPart]:
    """The parts of *rec* not yet in the registry, leaving out a part whose
    setting in *blk* (the plugin's ``native`` block) names a file of its own."""
    blk = blk or {}
    return [p for p in rec.parts
            if not (p.role != "model" and (blk.get(p.role) or "").strip())
            and registered_file(p.filename) is None]


def missing_model_message(blk: Optional[dict] = None) -> str:
    rec = RECOMMENDED_VIDEO_MODELS[0]
    total = sum(p.size_bytes for p in rec.parts) / 1024 ** 3
    pulls = "; ".join(f"localm pull {p.spec} --type {p.model_type} --sha256 {p.sha256}"
                      for p in missing_parts(rec, blk) or rec.parts)
    return (f"No native video model is set up. The recommended one is {rec.name} "
            f"({total:.1f} GB in {len(rec.parts)} files): {pulls}. Or set "
            "Settings > Media > Video > Native model and its text encoder and VAE.")


# stable-diffusion.cpp puts this in front of every high-noise tensor name that
# does not start with it (model_loader.cpp), so the file's own names must be bare.
_HIGH_NOISE_PREFIX = "model.high_noise_diffusion_model."
_WAN_PROBE_TENSOR = "blocks.0.self_attn.q.weight"


def _tensor_prefix(path: Path) -> Optional[str]:
    """The prefix in front of the Wan block names of the model file *path*
    (``""`` for bare names), or None when the names cannot be read."""
    read = families.read_tensors(path)
    if not read:
        return None
    for name in read[0]:
        if name.endswith(_WAN_PROBE_TENSOR):
            return name[:-len(_WAN_PROBE_TENSOR)]
    return None


def _high_noise(blk: dict, main_info, main_label: str,
                main_path: Path) -> Optional[tuple[str, Path]]:
    """``(name, path)`` of the settings' high-noise model, checked to be another
    file than the main model (*main_path*) and a diffusion model of the same
    family and variant as it (*main_info*, labelled *main_label*), or None when
    none is set. Raises ``_ModelError`` naming both files when they do not pair."""
    value = (blk.get("high_noise_model") or "").strip()
    if not value:
        return None
    path = _resolve_file(value, "high-noise model")
    name = display_name(value)
    if path.resolve() == Path(main_path).resolve():
        raise _ModelError(
            f"The high-noise model is the same file as the native model ('{main_label}'). "
            "Set the high-noise half of the Wan 2.2 A14B pair there, or clear it.")
    info = families.inspect_file(path)
    if main_info is None or info.kind != "diffusion" or info.as_dict() != main_info.as_dict():
        raise _ModelError(
            f"The high-noise model '{name}' does not pair with '{main_label}': both must be "
            "the two halves of one Wan 2.2 A14B model (high noise and low noise). Set the "
            "low-noise half as the native model in Settings > Media > Video, or clear the "
            "high-noise model.")
    prefix = _tensor_prefix(path)
    if prefix not in (None, "", _HIGH_NOISE_PREFIX):
        raise _ModelError(
            f"The high-noise model '{name}' names its weights '{prefix}...', and "
            "stable-diffusion.cpp loads a high-noise model only from a file with plain "
            "weight names, such as the Wan 2.2 A14B GGUF files (for example "
            "QuantStack/Wan2.2-I2V-A14B-GGUF). Use such a file, or the ComfyUI backend "
            "for this one.")
    return name, path


_NOISE_WORD = {"high": re.compile(r"high[\W_]*noise|(?:^|[\W_])high(?:$|[\W_])"),
               "low": re.compile(r"low[\W_]*noise|(?:^|[\W_])low(?:$|[\W_])")}


def _noise_half(name: str) -> Optional[str]:
    """``"high"`` or ``"low"`` when the file name *name* says which noise half it
    is (``HighNoise``, ``high_noise``, ``_high_``, ``-low-``), else None."""
    stem = Path(name).stem.lower()
    said = [half for half, rx in _NOISE_WORD.items() if rx.search(stem)]
    return said[0] if len(said) == 1 else None


def swap_note(model: str, high_noise_model: str) -> Optional[str]:
    """A note when the file names of the native model (the low-noise slot) and
    the high-noise model say the opposite halves, or None. The two halves have
    the same layout, so only the names can tell them apart."""
    low_name, high_name = display_name(model), display_name(high_noise_model)
    if _noise_half(low_name) == "high" or _noise_half(high_name) == "low":
        return (f"'{low_name}' is in the low-noise slot (Native model) and '{high_name}' in "
                "the high-noise slot, but their names say the opposite: they look swapped. "
                "The slot decides which half runs the first steps.")
    return None


def pair_defaults(model: str) -> Optional[dict]:
    """``families.Defaults.shown`` of the native model *model* (a registered name or
    path) running with a high-noise model, or None when it cannot be read."""
    try:
        values = families.defaults_for(families.inspect_file(_resolve_file(model, "model")),
                                       pair=True)
    except _ModelError:
        return None
    return values.shown() if values else None


def pair_error(model: str, high_noise_model: str) -> Optional[str]:
    """Why *high_noise_model* (a registered name or path) cannot be the high-noise
    half for the native model *model* (``_high_noise``), or None, also when either
    is blank. A model that cannot be resolved is left to the job, which names it."""
    if not model.strip() or not high_noise_model.strip():
        return None
    try:
        main = _resolve_file(model, "model")
    except _ModelError:
        return None
    try:
        _high_noise({"high_noise_model": high_noise_model}, families.inspect_file(main),
                    display_name(model), main)
    except _ModelError as e:
        return str(e)
    return None


def resolve_models(s: dict) -> dict:
    """The model files the native backend would load for settings *s*:
    ``{"key", "ctx", "label", "recommended", "family", "components",
    "notes", "defaults"}``, plus ``"registered"`` (``{role: registered name}``
    of the recommended set's files) when the recommended set is used. ``ctx`` also turns on diffusion flash attention.
    A set model's missing text encoder, VAE and CLIP vision encoder are
    picked from the registry (``pairing.build_context``). A set high-noise model
    (``_high_noise``) goes into ``ctx`` as ``high_noise_diffusion_model_path``
    and into ``components`` as ``high_noise_model``. Raises ``_ModelError``
    (``pairing.MissingComponents`` when a companion file is missing) with a
    user-facing reason when they cannot be resolved."""
    blk = _native_block(s)
    model = (blk.get("model") or "").strip()
    ctx: dict = {}
    rec = None
    if model:
        explicit = {}
        for key, _field in _COMPONENT_FIELDS:
            value = (blk.get(key) or "").strip()
            if value:
                explicit[key] = (display_name(value),
                                 _resolve_file(value, key.replace("_", "-")))
        label = display_name(model)
        main_path = _resolve_file(model, "model")
        built = pairing.build_context(main_path, label, explicit,
                                      where="Settings > Media > Video", media="video")
        ctx = dict(built["ctx"])
        ctx["diffusion_flash_attn"] = True
        info = built["info"]
        components = dict(built["components"])
        high = _high_noise(blk, info, label, main_path)
        notes = list(built["notes"])
        if high is not None:
            ctx["high_noise_diffusion_model_path"] = str(high[1])
            components["high_noise_model"] = {"name": high[0], "auto": False}
            swapped = swap_note(label, high[0])
            if swapped:
                notes.append(swapped)
            label = f"{label} + {high[0]}"
        if high is None and info.detail.get("variant") == "i2v-a14b":
            notes.append(f"'{label}' is one half of a Wan 2.2 A14B pair; set the other half "
                         "as the high-noise model in Settings > Media > Video for its full "
                         "quality (the native model is the low-noise half).")
        return {"key": tuple(sorted(ctx.items())), "ctx": ctx, "label": label,
                "recommended": None, "family": info.family,
                "components": components, "notes": notes,
                "defaults": families.defaults_for(info, pair=high is not None)}
    rec = RECOMMENDED_VIDEO_MODELS[0]
    if (blk.get("high_noise_model") or "").strip():
        raise _ModelError(
            "A high-noise model is set, but no native model: set the low-noise half of the "
            "Wan 2.2 A14B pair as the native model in Settings > Media > Video, or clear the "
            "high-noise model.")
    if missing_parts(rec, blk):
        raise _ModelError(missing_model_message(blk))
    registered = {}
    for part in rec.parts:
        hit = registered_file(part.filename)
        if hit is not None:
            ctx[_PART_FIELDS[part.role]] = str(hit[1])
            registered[part.role] = hit[0]
    label = rec.name
    for key, field in _COMPONENT_FIELDS:
        value = (blk.get(key) or "").strip()
        if value:
            ctx[field] = str(_resolve_file(value, key.replace("_", "-")))
    ctx["diffusion_flash_attn"] = True
    key = tuple(sorted(ctx.items()))
    return {"key": key, "ctx": ctx, "label": label, "recommended": rec,
            "family": "wan2.1", "components": {}, "notes": [], "defaults": rec.values,
            "registered": registered}


def _runtime_choice(s: dict) -> str:
    return (_native_block(s).get("runtime") or "auto").strip().lower() or "auto"


def on_processor(s: dict) -> bool:
    """Whether a job of settings *s* runs on the processor: the runtime it would use, if installed, is the
    CPU build, else that is the one chosen."""
    choice = _runtime_choice(s)
    rt = sd_runtime.resolve(choice)
    return (rt.backend if rt is not None else choice) == "cpu"


def _ensure_runtime(s: dict, say) -> sd_runtime.Runtime:
    return sd_runtime.ensure(_runtime_choice(s), on_progress=say)


def _pyav_problem() -> Optional[str]:
    try:
        from av.codec import Codec
        Codec("libx264", "w")
    except ImportError:
        return ("Writing the video needs PyAV, which is not installed. Install it with "
                "'uv pip install \"localm[voice]\"' (the installers include it).")
    except Exception as e:  # noqa: BLE001
        return f"PyAV cannot encode H.264 on this machine ({e})."
    return None


def ensure_available(s: dict, on_progress=None) -> tuple[bool, str]:
    """Check the model resolves and PyAV can write MP4, then install the
    runtime when needed. Never raises."""
    say = _say(on_progress)
    try:
        models = resolve_models(s)
    except _ModelError as e:
        return False, str(e)
    except Exception as e:  # noqa: BLE001
        return False, f"The native video model could not be checked: {e}"
    problem = _pyav_problem()
    if problem:
        return False, problem
    try:
        rt = _ensure_runtime(s, say)
    except sd_runtime.ProvisionError as e:
        return False, f"The native video runtime is not available: {e}"
    except Exception as e:  # noqa: BLE001
        return False, f"The native video runtime could not be prepared: {e}"
    return True, (f"Native video backend ready (stable-diffusion.cpp, {rt.backend}): "
                  f"{models['label']}.")


def status(s: dict) -> dict:
    """What the native backend would use, without installing or loading
    anything: ``runtime``, ``runtime_choice``, ``model`` (a name or file name),
    ``missing`` (the reason it cannot run, or None), ``loaded`` and
    ``recommended`` (its name, size and the parts not yet downloaded)."""
    rt = sd_runtime.resolve(_runtime_choice(s))
    family, components, parts, notes = None, {}, [], []
    try:
        models = resolve_models(s)
        model, missing = models["label"], None
        family, components, notes = models["family"], models["components"], models["notes"]
    except pairing.MissingComponents as e:
        model, missing, family, parts = None, str(e), e.family, e.missing
    except Exception as e:  # noqa: BLE001
        model, missing = None, str(e)
    rec = RECOMMENDED_VIDEO_MODELS[0]
    return {
        "runtime": rt.backend if rt else None,
        "runtime_choice": _runtime_choice(s),
        "model": model,
        "missing": missing,
        "family": family,
        "components": components,
        "missing_components": parts,
        "notes": notes,
        "loaded": shared.worker_pid() is not None,
        "recommended": {
            "name": rec.name, **rec.values.shown(),
            **{k: v for k, v in _native_block(s).items()
               if k in ("steps", "cfg_scale", "flow_shift") and v is not None},
            "size_bytes": sum(p.size_bytes for p in rec.parts),
            "parts": [{"role": p.role, "repo": p.repo, "file": p.file, "spec": p.spec,
                       "filename": p.filename, "size_bytes": p.size_bytes,
                       "sha256": p.sha256, "model_type": p.model_type}
                      for p in missing_parts(rec, _native_block(s))]},
    }


def free_vram(s: dict) -> bool:
    """Stop the worker so every byte of its VRAM is released."""
    return shared.free()


def held(s: dict) -> Optional[tuple]:
    """``(card, bytes)`` of the job's own model where the engine holds it already (``SdRunner.held``),
    else None."""
    key = shared.runner.loaded_key
    if not isinstance(key, tuple):
        return None
    now = shared.runner.held()
    if now is None:
        return None
    try:
        return now if resolve_models(s)["key"] == key[0] else None
    except Exception:  # noqa: BLE001
        return None


def vram_estimate_bytes(s: dict) -> Optional[int]:
    """Peak VRAM estimate for the configured model files (their size plus a
    fixed compute allowance), or None when they cannot be resolved."""
    try:
        models = resolve_models(s)
    except Exception:  # noqa: BLE001
        return None
    total = 0
    for key, value in models["ctx"].items():
        if key.endswith("_path"):
            try:
                total += Path(value).stat().st_size
            except OSError:
                return None
    return int(total * 1.2) + COMPUTE_ALLOWANCE_BYTES


def job_fps(fps: Optional[float], values: Optional[families.Defaults]) -> int:
    """The frame rate of a job, a whole number: *fps* when given, else the one of the model
    with the defaults *values*, else ``UNKNOWN_MODEL_FPS``."""
    return max(1, round(fps or (values.fps if values else None) or UNKNOWN_MODEL_FPS))


def _too_many_frames(seconds: float, fps: int) -> Optional[str]:
    wanted = max(1, round(float(seconds) * fps))
    if wanted <= MAX_FRAMES:
        return None
    return (f"The native backend makes at most {MAX_FRAMES} frames per clip "
            f"({seconds:g} s at {fps} fps is {wanted}); shorten the clip or "
            "lower the frame rate.")


def frame_count(seconds: float, fps: int) -> int:
    """Frames for *seconds* at *fps*, rounded to the 4k+1 counts video models
    take, at least 5 and at most ``MAX_FRAMES``."""
    raw = max(1, round(float(seconds) * int(fps)))
    k = max(1, round((raw - 1) / 4))
    return min(4 * k + 1, MAX_FRAMES)


def check_size(width: int, height: int) -> Optional[str]:
    if not (MIN_SIDE <= width <= MAX_SIDE and MIN_SIDE <= height <= MAX_SIDE) \
            or width % 16 or height % 16:
        return (f"Video size {width}x{height} must be {MIN_SIDE}..{MAX_SIDE} pixels per side "
                "and a multiple of 16 for the native backend.")
    return None


# The input files the native backend takes: the start image and the end image.
IMAGE_KEYS = ("start_image", "end_image")

# The models stable-diffusion.cpp conditions on an end image: Wan diffusion
# models by their description, the other families by version name.
_END_IMAGE_DESCS = frozenset({"Wan2.1-I2V-14B", "Wan2.2-I2V-14B", "Wan2.1-I2V-1.3B",
                              "Wan2.1-FLF2V-14B"})
_END_IMAGE_VERSIONS = frozenset({"Hunyuan Video", "LTXAV", "MiniMax-H3"})


# Wan 2.2 TI2V 5B uses an end image only together with a start image.
_END_WITH_START_DESCS = frozenset({"Wan2.2-TI2V-5B"})


def takes_end_image(info: dict, with_start: bool = False) -> bool:
    """True when the loaded model (*info* from the worker's load: ``version``,
    ``desc``) uses an end image, given a start image or not (*with_start*)."""
    desc = info.get("desc") or ""
    return (desc in _END_IMAGE_DESCS or (info.get("version") or "") in _END_IMAGE_VERSIONS
            or (with_start and desc in _END_WITH_START_DESCS))


def _end_image_refusal(name: str) -> str:
    return (f"{name} cannot end on a given image. Use a first-last-frame or image-to-video "
            "model (Wan 2.1 FLF2V or I2V, Wan 2.2 I2V A14B or TI2V 5B, Hunyuan Video, LTX-AV) "
            "in Settings > Media > Video, or leave the end image out.")


def _start_image_refusal(name: str) -> str:
    return (f"{name} is a text-to-video model and cannot start from an image. Set an "
            "image-to-video model (for example a Wan I2V model with its CLIP vision "
            "encoder) in Settings > Media > Video, or leave the start image out.")


def _stage_refusal(models: dict, loras: list) -> Optional[str]:
    """Why a LoRA of *loras* names a high- or low-noise stage the model set
    *models* (``resolve_models``) does not have, or None."""
    if "high_noise_diffusion_model_path" in models["ctx"]:
        return None
    for x in loras:
        stage = x.get("stage") or "both"
        if stage != "both":
            return (f"LoRA {x.get('name')}: {models['label']} is one model, so it has no "
                    f"{stage}-noise stage; set a high-noise model in Settings > Media > "
                    "Video or use the stage both.")
    return None


def lora_refusal(s: dict, loras: list) -> Optional[str]:
    """Why the LoRAs *loras* (``[{"name", "strength", "stage"?}]``) cannot be
    applied to the model the settings *s* resolve to (``pairing.resolve_loras``,
    or a stage the model set does not have), or None. A model set that does not resolve is left to ``ensure_available``,
    which reports it. Checked before any VRAM handover."""
    if not loras:
        return None
    try:
        models = resolve_models(s)
    except _ModelError:
        return None
    try:
        pairing.resolve_loras(list(loras), models.get("family"))
    except _ModelError as e:
        return str(e)
    return _stage_refusal(models, list(loras))


def refusal(*, model_overrides=None, placement=None, width=None, height=None,
            seconds=None, fps=None, input_image=None, s: Optional[dict] = None,
            unsupported=(), sample_method=None, scheduler=None, end_image=None,
            **_ignored) -> Optional[str]:
    """Why the native backend cannot honour a request with these inputs, or
    None. Checked before any download, VRAM handover or load. *unsupported*
    names keyword arguments the backend does not take. With *s* (the plugin
    settings), an unknown sampler in Settings is refused
    (``sampling.settings_refusal``), and with an *input_image* or *end_image* too
    a configured model known not to take a start or end image; others are
    checked once loaded. Without *fps* the clip's length is checked at the frame rate of
    the configured model."""
    if unsupported:
        return ("The native video backend does not support: "
                + ", ".join(sorted(unsupported)) + ".")
    if model_overrides:
        return ("Workflow model choices apply to ComfyUI. The native backend uses "
                "the model set in Settings > Media > Video > Native model.")
    if placement:
        return ("Per-component GPU placement applies to ComfyUI only; turn it off or "
                "use the ComfyUI backend.")
    try:
        sampling.check_sample_method(sample_method)
        sampling.check_scheduler(scheduler)
    except ValueError as e:
        return str(e)
    if (width is None) != (height is None):
        return "Give both width and height, or neither."
    if width is not None and height is not None:
        bad = check_size(int(width), int(height))
        if bad:
            return bad
    if seconds is not None and fps is None and s is not None:
        try:
            fps = job_fps(None, resolve_models(s)["defaults"])
        except Exception:  # noqa: BLE001 - the job itself names what is wrong with the model.
            fps = None
    if seconds is not None and fps is not None:
        bad = _too_many_frames(seconds, job_fps(fps, None))
        if bad:
            return bad
    if s is not None:
        bad = sampling.settings_refusal(_native_block(s), "video")
        if bad:
            return bad
    if input_image and s is not None:
        try:
            rec = resolve_models(s)["recommended"]
        except Exception:  # noqa: BLE001
            rec = None
        if rec is not None and not rec.start_image:
            return _start_image_refusal(rec.name)
    if end_image and s is not None:
        try:
            rec = resolve_models(s)["recommended"]
        except Exception:  # noqa: BLE001
            rec = None
        if rec is not None and not rec.end_image:
            return _end_image_refusal(rec.name)
    return None


def _write_mp4(out_path: Path, result: dict, fps: int) -> None:
    import av
    from PIL import Image
    w, h, c = result["width"], result["height"], result["channel"]
    mode = {3: "RGB", 4: "RGBA"}.get(c)
    if mode is None:
        raise ValueError(f"the runtime returned frames with {c} channels")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp.mp4")
    try:
        with av.open(str(tmp), mode="w", format="mp4") as container:
            vs = container.add_stream("libx264", rate=int(fps))
            video = vs.codec_context
            video.width = w - w % 2
            video.height = h - h % 2
            video.pix_fmt = "yuv420p"
            video.options = {"crf": "18"}
            audio = result.get("audio")
            astream = None
            if audio:
                astream = container.add_stream("aac", rate=int(audio["sample_rate"]))
                astream.codec_context.layout = ("mono" if audio["channels"] == 1
                                                else "stereo")
            for raw in result["frames"]:
                img = Image.frombytes(mode, (w, h), raw).convert("RGB")
                if (video.width, video.height) != (w, h):
                    img = img.crop((0, 0, video.width, video.height))
                frame = av.VideoFrame.from_image(img)
                for packet in vs.encode(frame):
                    container.mux(packet)
            for packet in vs.encode():
                container.mux(packet)
            if astream is not None and audio is not None:
                layout = "mono" if audio["channels"] == 1 else "stereo"
                af = av.AudioFrame(format="flt", layout=layout,
                                   samples=int(audio["sample_count"]))
                af.planes[0].update(audio["data"])
                af.sample_rate = int(audio["sample_rate"])
                for packet in astream.encode(af):
                    container.mux(packet)
                for packet in astream.encode():
                    container.mux(packet)
        os.replace(tmp, out_path)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _load_init_image(path: Path, width: int, height: int,
                     say: Optional[Callable[[str], None]] = None,
                     what: str = "start image") -> dict:
    """The image at *path* as RGB pixels at *width* x *height*; the resize is
    said through *say* (``sampling.resize_note``), naming the image *what*."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        if (im.width, im.height) != (width, height):
            note = sampling.resize_note((im.width, im.height), (width, height), what)
            if note and say is not None:
                say(note)
            im = im.resize((width, height), Image.Resampling.LANCZOS)
        return {"width": width, "height": height, "channel": 3, "data": im.tobytes()}


class _EventRelay:
    """The worker-event handler for one job: status lines to *say*, preview
    frames to *on_preview*. ``flush`` shows any held warning lines and must be
    called when the job ends. Weight loads reported after sampling has started
    (weights streamed in per step) are not shown."""

    def __init__(self, say, on_preview=None, cancel_check=None):
        self._say = say
        self._on_preview = on_preview
        self._phase = None
        self._sampled = False
        self._warnings = RecoveredWarnings(say, cancel_check)

    def flush(self) -> None:
        self._warnings.flush()

    def begin_attempt(self) -> None:
        """A generation starts: show the lines held from before it."""
        self._warnings.flush()

    def budget_retry(self) -> None:
        """The generation is retried without its VRAM budget: drop the held
        lines of the refused attempt and show the reload's progress."""
        self._warnings.budget_retry()
        self._sampled = False

    def __call__(self, event) -> None:
        kind = event[0]
        if kind == "log":
            self._warnings.line(event[2])
            return
        if kind == "preview":
            if self._on_preview is not None:
                self._on_preview(event[1])
            return
        info = event[1]
        phase, step, steps = info.get("phase"), info.get("step", 0), info.get("steps", 0)
        if phase == "loading" and self._sampled:
            self._phase = phase
            return
        if phase == "sampling":
            self._sampled = True
            self._warnings.sampling()
            secs = info.get("secs") or 0.0
            rate = f" ({secs:.1f} s/step)" if secs else ""
            self._say(f"Step {step}/{steps}{rate}")
        elif phase != self._phase:
            self._say({"decoding": "Decoding frames...",
                       "encoding": "Encoding the image..."}.get(phase, "Loading weights..."))
        self._phase = phase


def _event_relay(say, on_preview=None, cancel_check=None) -> _EventRelay:
    return _EventRelay(say, on_preview, cancel_check)


def _decode_tile(info: dict, width: int, height: int, frames: int,
                 say: Callable[[str], None], backend: Optional[str] = None) -> Optional[int]:
    """The VAE decode tile size for a *width* x *height* clip of *frames*
    frames, from the load *info*'s ``max_tensor_bytes``
    (``vaetile.device_limit`` on runtime *backend*) and ``version``:
    ``vaetile.hunyuan_decode_tile_size`` for HunyuanVideo, else
    ``vaetile.wan_decode_tile_size`` for the Wan VAE its ``wan_vae_conv``
    names. Says the tiling through *say* when there is one. None decodes in
    one piece. Raises ``vaetile.DecodeTooLarge`` when no tile fits the
    device."""
    limit, assumed = vaetile.device_limit(backend, info.get("max_tensor_bytes"))
    version = info.get("version") or ""
    if version == "Hunyuan Video":
        tile = vaetile.hunyuan_decode_tile_size(width, height, frames, limit)
    else:
        vae = vaetile.wan_vae(version, info.get("wan_vae_conv"))
        tile = vaetile.wan_decode_tile_size(width, height, frames, limit, vae)
    if tile and limit:
        say(vaetile.tiling_note(tile, width, height, limit, assumed))
    return tile


def _attention_refusal(runner, rt, info: dict, label: str, width: int, height: int,
                       frames: int, fps: int,
                       say: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """None when the clip's longest attention op (``attention.dispatch_seconds``
    at the worker's measured ``attention_rate`` on the load *info*'s
    ``compute_devices``) stays within the safe share of how long those devices
    may run one job before they are reset (``gpureset.reset_limit``), else the
    reason to refuse it, naming the longest clip that fits. Other runtimes, and
    devices no job length resets, get None. A rate that could not be measured
    refuses. A limit localm could not read is said through *say*."""
    if rt.backend != "vulkan":
        return None
    from localm.debuglog import logger
    limit = gpureset.reset_limit(info.get("compute_devices"))
    if limit.safe_seconds is None:
        logger.info("native video: no Vulkan attention time limit: %s", limit.reason)
        return None
    if not limit.known and say is not None:
        say(f"{limit.reason}.")
    runtimes = sd_runtime.other_gpu_runtimes()
    try:
        rate = runner.attention_rate(rt.path, devices=attention.compute_device_names(info))
    except SdWorkerError as e:
        rate, problem = None, f" ({e})"
    else:
        problem = ""
    if not rate:
        hint = f" Pick the {' or '.join(runtimes)} runtime in {RUNTIME_PLACE}." if runtimes else ""
        return (f"localm could not measure how fast this GPU runs {label}'s attention on the "
                f"Vulkan runtime{problem}, so it cannot tell whether each sampling step stays "
                f"under {limit.safe_seconds:g} s. {limit.reason}.{hint}")
    att = attention.video_attention(info.get("version") or "", info.get("desc") or "",
                                    info.get("dit_hidden"), info.get("dit_patch"))
    secs = attention.dispatch_seconds(att, width, height, frames, rate)
    logger.info("native video: Vulkan attention rate %.3g FLOP/s on %s; one attention op of "
                "%dx%dx%d takes about %.2f s; limit: %s", rate,
                ", ".join(attention.compute_device_names(info)) or "the default device",
                width, height, frames, secs, limit.reason)
    if secs <= limit.safe_seconds:
        return None
    most = attention.max_frames(att, width, height, rate, limit.safe_seconds)
    fit = (f"Make it at most {most} frames ({most / fps:.1f} s at {fps} fps) at this size, "
           "or lower the size" if most else "Lower the size")
    return (f"{frames} frames at {width}x{height} is too much for {label} on the Vulkan runtime "
            f"on this GPU: each sampling step would run one attention job of about {secs:.1f} s "
            f"on the GPU. {attention.limit_sentence(limit)} "
            f"{fit}{attention.runtime_hint(RUNTIME_PLACE, runtimes)}.")


SDCPP_MOE_BOUNDARY = 0.875


def _switch_line(two_models: bool, high_noise_steps: Optional[int], steps: Optional[int],
                 boundary, *, chosen: bool = True) -> str:
    """The job-output line saying what switches a two-model job from the
    high-noise to the low-noise model: the step count *high_noise_steps* of
    *steps*, else the noise-level *boundary* (None: stable-diffusion.cpp's
    ``SDCPP_MOE_BOUNDARY``), *chosen* in Settings or the model's own. ``""`` for a one-model job; ``"refuse:<reason>"``
    when *high_noise_steps* does not leave each model at least one step."""
    if not two_models:
        return ""
    if high_noise_steps is not None:
        if not steps or not 0 < high_noise_steps < steps:
            total = f"the {steps} steps" if steps else "the steps (set Steps)"
            return (f"refuse:High-noise steps {high_noise_steps} must be fewer than {total} "
                    "and at least 1, so each model runs at least one step.")
        line = (f"The high-noise model runs the first {high_noise_steps} of {steps} steps, the "
                f"low-noise model the other {steps - high_noise_steps} (High-noise steps).")
        if boundary is not None and chosen:
            line += " The high-noise boundary in Settings is not used: the step count decides."
        return line
    level = f"{float(boundary):g}" if boundary is not None else (
        f"{SDCPP_MOE_BOUNDARY:g}, stable-diffusion.cpp's default")
    return (f"The high-noise model runs until the noise level drops under {level} "
            + ("(Native high-noise boundary)" if chosen else "(this model's own)")
            + ", then the low-noise model takes over.")


def generate(s: dict, prompt: str, out_path: Path, **kwargs) -> tuple[bool, str]:
    """Generate one clip of *prompt* into *out_path*; see ``_generate``.
    Never raises: an unexpected error becomes ``(False, message)``."""
    try:
        return _generate(s, prompt, out_path, **kwargs)
    except Exception as e:  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("native video generation failed: %s: %s", type(e).__name__, e)
        return False, f"Native video generation failed: {type(e).__name__}: {e}"


def _generate(s: dict, prompt: str, out_path: Path, *,
              self_url: Optional[str] = None,
              write_sidecar: bool = True,
              instance_token: Optional[str] = None,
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
              model_overrides: Optional[dict] = None,
              swap: bool = False,
              delete_outputs: Optional[bool] = None,
              cancel_check=None,
              placement: Optional[dict] = None,
              on_progress=None,
              loras: Optional[list] = None,
              sample_method: Optional[str] = None,
              scheduler: Optional[str] = None,
              high_noise_steps: Optional[int] = None,
              on_preview=None,
              on_queue_state: Optional[Callable[[str], None]] = None,
              **unsupported) -> tuple[bool, str]:
    """Generate one clip of *prompt* into *out_path* (MP4, H.264, with an AAC
    track when the model returns audio). Returns ``(ok, message)``. Writes only
    *out_path* and, when *write_sidecar*, ``<out_path>.json``.

    ComfyUI-only inputs (``model_overrides``, ``placement``) and keyword
    arguments this backend does not take are refused with a reason.
    ``delete_outputs`` has nothing to act on (there is no second copy). *swap*
    asks this backend to unload the chat model itself, used when the caller's
    own unload did not succeed. *loras* (``[{"name", "strength"}]``) name
    registered LoRAs (``pairing.resolve_loras``). *on_preview*, when given,
    receives ``{"step", "steps", "width", "height", "png"}`` for each
    in-progress frame the worker makes. *on_queue_state* is called while the
    job waits for another image or video job (``shared.held``). *end_image* is
    the clip's last frame; a model that does not use one (:func:`takes_end_image`)
    is refused by name. *high_noise_steps* is how many of the steps the
    high-noise model of a two-model job runs (the rest go to the low-noise
    model, on one schedule of *steps*); it decides the switch instead of the
    Settings noise-level boundary, says so in the job output, and is not used
    without a high-noise model. Without it the boundary decides, also said. *fps*,
    size, *steps*, *cfg*, flow shift and boundary left unset are those of Settings, else
    those of the model (``families.defaults_for``)."""
    say = _say(on_progress)
    refused = refusal(model_overrides=model_overrides, placement=placement,
                      width=width, height=height, seconds=seconds, fps=fps,
                      input_image=input_image, s=s, unsupported=tuple(unsupported),
                      sample_method=sample_method, scheduler=scheduler, end_image=end_image)
    if refused:
        return False, refused
    started = time.monotonic()
    try:
        models = resolve_models(s)
        rt = _ensure_runtime(s, say)
    except sd_runtime.ProvisionError as e:
        return False, f"The native video runtime is not available: {e}"
    except _ModelError as e:
        return False, str(e)
    problem = _pyav_problem()
    if problem:
        return False, problem
    blk = _native_block(s)
    rec = models["recommended"]
    defaults = models.get("defaults")
    fps = job_fps(fps, defaults)
    refused = sampling.settings_refusal(blk, "video", steps)
    if refused:
        return False, refused
    try:
        lora_files, lora_notes = pairing.resolve_loras(list(loras or []), models.get("family"))
    except _ModelError as e:
        return False, str(e)
    two_models = "high_noise_diffusion_model_path" in models["ctx"]
    refused = _stage_refusal(models, lora_files)
    if refused:
        return False, refused
    if blk.get("moe_boundary") is not None and not two_models:
        say("The high-noise boundary in Settings applies only with a high-noise model, so it "
            "is not used for this job.")
    if high_noise_steps is not None and not two_models:
        say("High-noise steps apply only with a high-noise model, so they are not used for "
            "this job.")
        high_noise_steps = None
    lora_entries = []
    for x in lora_files:
        stage = x.get("stage") or "both"
        for high in ((False, True) if two_models and stage == "both"
                     else (stage == "high",)):
            lora_entries.append({"path": x["path"], "multiplier": x["multiplier"],
                                 "is_high_noise": high})
    for note in list(models.get("notes") or ()) + lora_notes:
        say(note)
    if lora_files:
        say("LoRA: " + ", ".join(f"{x['name']} ({x['multiplier']:g})" for x in lora_files) + ".")
    if any(c.get("auto") for c in (models.get("components") or {}).values()):
        say("Using " + pairing.describe_components(models["components"]) + ".")
    if width is None or height is None:
        width, height = ((defaults.width, defaults.height) if defaults else
                         (DEFAULT_WIDTH, DEFAULT_HEIGHT))
    width, height = int(width), int(height)
    frames = frame_count(seconds, fps)
    if swap and self_url:
        from localm.media.comfy_client import _localm_unload
        say("Freeing VRAM: unloading the chat model...")
        _localm_unload(self_url, instance_token, media=False, on_failure=say, label="video")
    relay = _event_relay(say, on_preview, cancel_check)
    runner = shared.runner
    if seed is None or seed < 0:
        seed = secrets.randbelow(2 ** 31)
    steps = steps or blk.get("steps") or (defaults.steps if defaults else None)
    cfg_scale = cfg if cfg is not None else (
        blk.get("cfg_scale") if blk.get("cfg_scale") is not None
        else (defaults.cfg_scale if defaults else None))
    flow_shift = blk.get("flow_shift") if blk.get("flow_shift") is not None else (
        defaults.flow_shift if defaults else None)
    boundary = blk.get("moe_boundary") if blk.get("moe_boundary") is not None else (
        defaults.moe_boundary if defaults else None)
    negative = negative_prompt if negative_prompt is not None else (
        rec.negative_prompt if rec else "")
    switch = _switch_line(two_models, high_noise_steps, steps, boundary,
                          chosen=blk.get("moe_boundary") is not None or boundary is None)
    if switch.startswith("refuse:"):
        return False, switch[len("refuse:"):]
    if switch:
        say(switch)
    with shared.held(say, cancel_check, on_queue_state) as acquired:
        if not acquired:
            return False, "Cancelled."
        shared.cancel_idle_timer()
        cancelled = False
        try:
            ctx = models["ctx"]
            key = (models["key"], rt.backend)
            if runner.loaded_key != key or not runner.is_alive():
                say(f"Loading {models['label']} (stable-diffusion.cpp, {rt.backend})...")
                ctx = sd_budget.reload_ctx(runner, ctx, rt.backend, say,
                                           cancel_check, devices=rt.devices, runtime_dir=rt.path)
            info = runner.ensure_loaded(key, rt.path, ctx,
                                        extra_dirs=rt.extra_dirs, on_event=relay,
                                        cancel_check=cancel_check)
            if not info.get("video"):
                runner.shutdown()
                return False, (f"{models['label']} ({info.get('version') or 'unknown'}) is not "
                               "a video generation model.")
            if input_image and "-T2V-" in (info.get("desc") or ""):
                return False, _start_image_refusal(models["label"])
            if end_image and not takes_end_image(info, with_start=bool(input_image)):
                if (info.get("desc") or "") in _END_WITH_START_DESCS:
                    return False, (f"{models['label']} uses an end image only together with a "
                                   "start image; give a start image too.")
                return False, _end_image_refusal(models["label"])
            init = (_load_init_image(Path(input_image), width, height, say)
                    if input_image else None)
            last = (_load_init_image(Path(end_image), width, height, say, "end image")
                    if end_image else None)
            too_long = _attention_refusal(runner, rt, info, models["label"], width, height,
                                          frames, int(fps), say)
            if too_long:
                return False, too_long
            try:
                tile = _decode_tile(info, width, height, frames, say, rt.backend)
            except vaetile.DecodeTooLarge as e:
                return False, (f"This video cannot be decoded on the GPU: {e}. Lower the size "
                               "or pick another GPU runtime in Settings > Media > Video > "
                               "Native runtime.")
            params = {
                "moe_boundary": (boundary
                                 if "high_noise_diffusion_model_path" in ctx
                                 and high_noise_steps is None else None),
                "high_noise_steps": high_noise_steps,
                "prompt": prompt, "negative_prompt": negative,
                "width": width, "height": height, "seed": int(seed),
                "video_frames": frames, "fps": int(fps),
                "steps": steps, "cfg_scale": cfg_scale, "flow_shift": flow_shift,
                "sample_method": sample_method or blk.get("sample_method") or None,
                "scheduler": scheduler or blk.get("scheduler") or None,
                "init_image": init, "end_image": last,
                "preview": on_preview is not None,
                "loras": lora_entries,
                "vae_tile_size": tile,
            }
            if negative_prompt and cfg_scale is not None and abs(float(cfg_scale) - 1.0) < 1e-5:
                say("The negative prompt has no effect at CFG 1. Raise CFG to apply it.")
            say(f"Generating {frames} frames at {width}x{height}, {fps} per second"
                + (f", {steps} steps" if steps else "")
                + (f", CFG {float(cfg_scale):g}" if cfg_scale is not None else "")
                + f", seed {seed}...")

            def reload_model(load: dict) -> None:
                runner.ensure_loaded(key, rt.path, load, extra_dirs=rt.extra_dirs,
                                     on_event=relay, cancel_check=cancel_check)

            relay.begin_attempt()
            result = sd_budget.call_within_budget(
                runner, lambda: runner.generate_video(params, on_event=relay,
                                                      cancel_check=cancel_check),
                reload_model, say, on_retry=relay.budget_retry, cancel_check=cancel_check)
        except SdCancelled:
            cancelled = True
            return False, "Cancelled."
        except SdWorkerError as e:
            return False, f"Native video generation failed: {e}"
        except (OSError, ValueError) as e:
            return False, f"Native video generation failed: {e}"
        finally:
            relay.flush()
            shared.after_job(cancelled)
    out_fps = int(result.get("fps") or fps)
    say(f"Encoding {len(result['frames'])} frames to MP4...")
    try:
        _write_mp4(Path(out_path), result, out_fps)
    except Exception as e:  # noqa: BLE001
        return False, f"The generated video could not be written: {e}"
    elapsed = time.monotonic() - started
    warning = ""
    if write_sidecar:
        try:
            Path(out_path).with_suffix(Path(out_path).suffix + ".json").write_text(json.dumps(
                {k: v for k, v in {
                    "prompt": prompt, "negative_prompt": negative or None, "seed": int(seed),
                    "cfg": cfg_scale, "steps": steps, "flow_shift": flow_shift,
                    "moe_boundary": params["moe_boundary"],
                    "high_noise_steps": high_noise_steps,
                    "sample_method": params["sample_method"],
                    "scheduler": params["scheduler"],
                    "width": result["width"], "height": result["height"],
                    "frames": len(result["frames"]), "fps": out_fps,
                    "seconds": round(len(result["frames"]) / out_fps, 2),
                    "input_image": str(input_image) if input_image else None,
                    "end_image": str(end_image) if end_image else None,
                    "backend": "native",
                    "model": (models.get("registered") or {}).get("model") or models["label"],
                    "components": ({k: v["name"] for k, v in
                                    (models.get("components") or {}).items()}
                                   or {k: v for k, v in
                                       (models.get("registered") or {}).items()
                                       if k != "model"} or None),
                    "loras": [{"name": x["name"], "strength": x["multiplier"],
                               **({"stage": x["stage"]}
                                  if x.get("stage", "both") != "both" else {}),
                               **({} if x.get("checked", True) else {"family_checked": False})}
                              for x in lora_files] or None,
                    "runtime": f"stable-diffusion.cpp {sd_runtime.pins.TAG} ({rt.backend})",
                    "elapsed_seconds": round(elapsed, 1),
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }.items() if v is not None}, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            warning = (f"WARNING: the reproducibility sidecar could not be saved ({e}); "
                       "the video itself was saved.")
    message = (f"Saved {Path(out_path).name} ({len(result['frames'])} frames, "
               f"{result['width']}x{result['height']} at {out_fps} fps, seed {seed}, "
               f"{elapsed:.0f} s).")
    return True, f"{message} {warning}".strip()
