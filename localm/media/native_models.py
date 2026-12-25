# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-request model choices for the native image and video backends, and the
route the media pages fill their model pickers from.

A request may name the main model and any component slot by REGISTERED model
name only (never a path), plus registered LoRAs with strengths. The choice is
laid over the plugin's ``native`` settings block for that one job: an empty
value clears the setting, so the slot is picked automatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from localm.media.sdcpp import sampling
from localm.media.sdcpp.pairing import MEDIA_SLOTS

MAX_LORAS = 8
MAX_BATCH = 16
UPSCALER_TYPE = "upscaler"

MUSIC_KEYS = ("dit", "text_encoder", "vae", "lm", "vocoder")
# Music choice keys that name no model: the ACE-Step 1.5 variant ("turbo" or "base") of a
# .safetensors DiT without its config.json.
MUSIC_OPTION_KEYS = ("variant",)
MUSIC_VARIANTS = ("turbo", "base")


def media_keys(media: str) -> tuple:
    """The model slot keys a *media* request may set (each holds a model name)."""
    if media == "music":
        return MUSIC_KEYS
    return ("model",) + MEDIA_SLOTS[media] + (("high_noise_model",) if media == "video" else ())


class LoraChoice(BaseModel):
    name: str
    strength: float = Field(default=1.0, ge=-4.0, le=4.0, allow_inf_nan=False)
    stage: Literal["both", "high", "low"] = "both"


class HiresChoice(BaseModel):
    """The hires-fix pass of a native image job: the first pass is upscaled by
    *scale* with *upscaler* (a ``sampling.HIRES_UPSCALER_LIBRARY_NAMES`` id; the
    ``model`` id needs *model*, a registered upscaler) and sampled again for
    *steps* steps (0 keeps the job's steps) at *denoise* strength. A field left
    out (None) takes the selected model's suggestion
    (``sampling.suggested_hires`` / ``sampling.fill_hires``) when the job runs."""
    upscaler: Optional[str] = None
    model: Optional[str] = None
    scale: Optional[float] = Field(default=None, ge=sampling.MIN_HIRES_SCALE,
                                   le=sampling.MAX_HIRES_SCALE, allow_inf_nan=False)
    steps: Optional[int] = Field(default=None, ge=0, le=sampling.MAX_HIRES_STEPS)
    denoise: Optional[float] = Field(default=None, ge=sampling.MIN_HIRES_DENOISE, le=1.0,
                                     allow_inf_nan=False)


MAX_REF_IMAGES = 4
MAX_EMBEDDINGS = 16
MAX_IMAGE_DATA_CHARS = 48 * 1024 * 1024
MAX_INPUT_SIDE = 4096
MIN_INPUT_SIDE = 8
CONTROL_PREPROCESS = ("none", "canny")
_DATA_URL_PREFIXES = ("data:image/png;base64,", "data:image/jpeg;base64,",
                      "data:image/webp;base64,")
_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "MPO", "WEBP"})


class ControlChoice(BaseModel):
    """A ControlNet pass of a native image job: the registered ControlNet
    *model*, the control *image* (a data URL), its *strength*, and
    *preprocess* (``none`` uses the image as given, ``canny`` turns it into an
    edge map first)."""
    model: str
    image: str
    strength: float = Field(default=0.9, ge=0.0, le=2.0, allow_inf_nan=False)
    preprocess: str = "none"


def decode_image_data(raw: Optional[str], what: str) -> bytes:
    """The encoded image in the data URL *raw* (PNG, JPEG or WebP, each side
    ``MIN_INPUT_SIDE`` to ``MAX_INPUT_SIDE`` pixels). Only the header is
    decoded to check it. Raises ``ValueError`` naming *what* when *raw* is not
    such an image."""
    import base64
    import binascii
    import io

    from PIL import Image, UnidentifiedImageError
    text = (raw or "").strip()
    prefix = next((p for p in _DATA_URL_PREFIXES if text[:len(p)].lower() == p), None)
    if prefix is None:
        raise ValueError(f"The {what} must be a PNG, JPEG or WebP image sent as a data URL.")
    if len(text) > MAX_IMAGE_DATA_CHARS:
        raise ValueError(f"The {what} is larger than {MAX_IMAGE_DATA_CHARS // (1024 * 1024)} MB.")
    try:
        data = base64.b64decode(text[len(prefix):], validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"The {what} is not valid base64 data.") from e
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h) = im.format, im.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError(f"The {what} could not be read as an image.") from e
    if fmt not in _IMAGE_FORMATS:
        raise ValueError(f"The {what} must be a PNG, JPEG or WebP image.")
    if not (MIN_INPUT_SIDE <= w <= MAX_INPUT_SIDE and MIN_INPUT_SIDE <= h <= MAX_INPUT_SIDE):
        raise ValueError(f"The {what} is {w}x{h}; each side must be {MIN_INPUT_SIDE} to "
                         f"{MAX_INPUT_SIDE} pixels.")
    return data


def check_image_inputs(*, input_image: Optional[str], input_image_data: Optional[str],
                       mask: Optional[str], ref_images: Optional[list],
                       control: Optional[ControlChoice]) -> dict:
    """A request's images decoded and checked (``decode_image_data``):
    ``{"init_image", "mask", "ref_images", "control_image"}`` with the encoded
    bytes, None or ``[]`` for an unset one. Raises ``ValueError`` when an
    image is bad, *input_image* (a path) and *input_image_data* are both set, a
    mask has no base image, there are more than ``MAX_REF_IMAGES`` references,
    or the control preprocess is unknown."""
    if input_image and input_image_data:
        raise ValueError("Send the base image as a path or as image data, not both.")
    if mask and not (input_image or input_image_data):
        raise ValueError("A mask needs a base image: set the input image first.")
    refs = list(ref_images or [])
    if len(refs) > MAX_REF_IMAGES:
        raise ValueError(f"At most {MAX_REF_IMAGES} reference images per job.")
    if control is not None and control.preprocess not in CONTROL_PREPROCESS:
        raise ValueError(f"Unknown control preprocess '{control.preprocess}'. Allowed: "
                         + ", ".join(CONTROL_PREPROCESS) + ".")
    return {
        "init_image": decode_image_data(input_image_data, "base image")
        if input_image_data else None,
        "mask": decode_image_data(mask, "mask") if mask else None,
        "ref_images": [decode_image_data(r, f"reference image {i + 1}")
                       for i, r in enumerate(refs)],
        "control_image": decode_image_data(control.image, "control image")
        if control is not None else None,
    }


def _check_typed_name(name: str, model_types: tuple, label: str, reg: dict) -> str:
    name = (name or "").strip()
    entry = reg.get(name) if name else None
    if not isinstance(entry, dict) or entry.get("model_type") not in model_types:
        raise ValueError(f"'{name}' is not a registered {label}." if name
                         else f"Pick a {label}.")
    return name


def validate_addons(control: Optional[ControlChoice], embeddings: Optional[list],
                    reg: Optional[dict] = None) -> dict:
    """A request's ControlNet and embeddings by registered name:
    ``{"control_net", "control_strength", "control_preprocess", "embeddings"}``
    (None / ``[]`` when unset). A name must be a registry entry of type
    ``controlnet`` / ``textual-inversion``, or ``unknown`` (and ``embedding``
    for an embedding); the backend checks the file is one. Raises ``ValueError`` with a user-facing reason."""
    names = [str(n) for n in (embeddings or [])]
    if len(names) > MAX_EMBEDDINGS:
        raise ValueError(f"At most {MAX_EMBEDDINGS} embeddings per job.")
    if control is None and not names:
        return {"control_net": None, "control_strength": None, "control_preprocess": None,
                "embeddings": []}
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    out = {"control_net": None, "control_strength": None, "control_preprocess": None,
           "embeddings": []}
    if control is not None:
        out["control_net"] = _check_typed_name(control.model, ("controlnet", "unknown"),
                                               "ControlNet", reg)
        out["control_strength"] = float(control.strength)
        out["control_preprocess"] = control.preprocess
    seen = []
    for n in names:
        n = _check_typed_name(n, ("textual-inversion", "unknown", "embedding"), "embedding",
                              reg)
        if n not in seen:
            seen.append(n)
    out["embeddings"] = seen
    return out


def upscaler_options(reg: Optional[dict] = None) -> list:
    """``[{"name", "file"}]``: the registered upscaler models whose file exists."""
    from localm.model_manager.registry import _entry_path
    from localm.pathsafe import is_unc_or_device_path
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    out = []
    for name, entry in sorted(reg.items()):
        if not isinstance(entry, dict) or entry.get("model_type") != UPSCALER_TYPE:
            continue
        raw = _entry_path(entry)
        if not raw or is_unc_or_device_path(raw):
            continue
        try:
            if not Path(raw).is_file():
                continue
        except OSError:
            continue
        out.append({"name": str(name), "file": raw.replace("\\", "/").rsplit("/", 1)[-1]})
    return out


def validate_upscaler(name: Optional[str], reg: Optional[dict] = None) -> str:
    """*name* when it is a registered upscaler model. Raises ``ValueError``."""
    name = (name or "").strip()
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    entry = reg.get(name) if name else None
    if not isinstance(entry, dict) or entry.get("model_type") != UPSCALER_TYPE:
        raise ValueError(f"'{name}' is not a registered upscaler model." if name
                         else "Pick an upscaler model.")
    return name


def validate_hires(hires: Optional[HiresChoice], reg: Optional[dict] = None) -> Optional[dict]:
    """*hires* as ``{"upscaler", "model", "scale", "steps", "denoise"}``, or None
    without one. A field the request left out (an empty upscaler included) is
    None, filled from the model's suggestion when the job runs
    (``sampling.fill_hires``). Raises ``ValueError`` with a user-facing reason."""
    if hires is None:
        return None
    upscaler = (hires.upscaler or "").strip() or None
    if upscaler is not None and upscaler not in sampling.HIRES_UPSCALER_LIBRARY_NAMES:
        raise ValueError(f"Unknown hires upscaler '{upscaler}'. Allowed: "
                         + ", ".join(sampling.HIRES_UPSCALER_LIBRARY_NAMES) + ".")
    model = None
    if upscaler == sampling.HIRES_MODEL_UPSCALER:
        model = validate_upscaler(hires.model, reg)
    return {"upscaler": upscaler, "model": model,
            "scale": None if hires.scale is None else float(hires.scale),
            "steps": None if hires.steps is None else int(hires.steps),
            "denoise": None if hires.denoise is None else float(hires.denoise)}


def check_generation_extras(sample_method: Optional[str], scheduler: Optional[str],
                            hires: Optional[HiresChoice], batch: int = 1) -> dict:
    """A request's sampler, scheduler, hires pass and batch count checked:
    ``{"sample_method", "scheduler", "hires", "batch"}`` with None for an unset
    one. A bad value is a 400."""
    try:
        if not 1 <= int(batch) <= MAX_BATCH:
            raise ValueError(f"Batch count must be between 1 and {MAX_BATCH}.")
        return {"sample_method": sampling.check_sample_method(sample_method),
                "scheduler": sampling.check_scheduler(scheduler),
                "hires": validate_hires(hires), "batch": int(batch)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def sampling_options() -> dict:
    """The sampler, scheduler and hires upscaler choices the media pages offer."""
    return {"sample_methods": list(sampling.SAMPLE_METHODS),
            "schedulers": list(sampling.SCHEDULERS),
            "hires_upscalers": [{"id": k, "label": v}
                                for k, v in sampling.HIRES_UPSCALER_LABELS.items()]}


def validate_choice(native_models: Optional[dict], media: str,
                    reg: Optional[dict] = None) -> dict:
    """*native_models* checked for *media*: keys ``model`` and that media's
    slots, values registered model names or ``""``; for music also ``variant``
    (``MUSIC_VARIANTS`` or ``""``). Returns the cleaned dict. Raises ``ValueError``
    with a user-facing reason."""
    if not native_models:
        return {}
    allowed = media_keys(media) + (MUSIC_OPTION_KEYS if media == "music" else ())
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    out = {}
    for key, value in native_models.items():
        if key not in allowed:
            raise ValueError(f"Unknown native {media} model slot '{key}'. Allowed: "
                             + ", ".join(allowed) + ".")
        value = str(value or "").strip()
        if key in MUSIC_OPTION_KEYS and media == "music":
            if value and value not in MUSIC_VARIANTS:
                raise ValueError(f"The ACE-Step 1.5 variant is one of {', '.join(MUSIC_VARIANTS)}; "
                                 f"'{value}' is not.")
        elif value and value not in reg:
            raise ValueError(f"'{value}' is not a registered model.")
        out[key] = value
    if media == "music":
        _check_v1_pairing(out, reg)
    return out


def _check_v1_pairing(choice: dict, reg: dict) -> None:
    """Raise ``ValueError`` when *choice* pairs its DiT with slots that model cannot
    take: an ACE-Step v1 checkpoint holds its own text encoder, VAE and vocoder; an
    ACE-Step v1 transformer takes its UMT5 text encoder, DCAE and vocoder in those slots
    and has no planner; an ACE-Step 1.5 DiT has no separate vocoder."""
    from localm.media.acestep_v1 import choice as v1
    from localm.media.acestep_v1 import parts as v1_parts
    dit = choice.get("dit", "")
    if v1.checkpoint_for(dit, reg) is not None:
        extra = [k for k in ("text_encoder", "vae", "vocoder", "lm") if choice.get(k)]
        if extra:
            raise ValueError("An ACE-Step v1 checkpoint holds its own text encoder, VAE and "
                             "vocoder and has no planner; clear the "
                             + ", ".join(extra) + " choice to use it.")
        return
    if v1.transformer_for(dit, reg) is not None:
        if choice.get("lm"):
            raise ValueError("ACE-Step v1 has no planner; clear the lm choice to use an "
                             "ACE-Step v1 transformer.")
        for slot, role in v1_parts.SLOT_ROLES.items():
            if choice.get(slot):
                v1_parts.slot_part(choice[slot], role, reg)
        return
    if dit and choice.get("vocoder"):
        raise ValueError("The vocoder slot applies to an ACE-Step v1 transformer; ACE-Step 1.5 "
                         "decodes with its VAE. Clear the vocoder choice.")


def validate_loras(loras: Optional[list], reg: Optional[dict] = None) -> list:
    """*loras* (``LoraChoice`` items) as ``[{"name", "strength"}]``, plus
    ``"stage"`` when it is not ``both``; each name must be a registered ``lora``
    entry. Raises ``ValueError``."""
    if not loras:
        return []
    if len(loras) > MAX_LORAS:
        raise ValueError(f"At most {MAX_LORAS} LoRAs per job.")
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    out = []
    for item in loras:
        name = item.name.strip()
        entry = reg.get(name)
        if not isinstance(entry, dict) or entry.get("model_type") != "lora":
            raise ValueError(f"'{name}' is not a registered LoRA.")
        stage = getattr(item, "stage", "both")
        out.append({"name": name, "strength": float(item.strength),
                    **({"stage": stage} if stage != "both" else {})})
    return out


def apply_choice(s: dict, choice: dict) -> dict:
    """Settings *s* with *choice* laid over its ``native`` block (a copy).
    When *choice* names a different main ``model`` than the settings, the
    settings' component slots are dropped, so only the choice's own slots and
    the automatic pick apply to that model; for music the same holds when the
    choice's ``dit`` runs on the other engine (ACE-Step v1 or 1.5) than the
    settings' ``dit``, and a choice of another ``dit`` drops the settings' ``variant``."""
    if not choice:
        return s
    out = dict(s)
    blk = dict(s.get("native") or {}) if isinstance(s.get("native"), dict) else {}
    if "model" in choice and choice["model"] != str(blk.get("model") or "").strip():
        for slot in set(MEDIA_SLOTS["image"]) | set(MEDIA_SLOTS["video"]) | {"high_noise_model"}:
            blk.pop(slot, None)
    if "dit" in choice and _music_engine_changes(str(blk.get("dit") or ""), choice["dit"]):
        for slot in MUSIC_KEYS[1:]:
            blk.pop(slot, None)
    if "dit" in choice and choice["dit"] != str(blk.get("dit") or "").strip():
        blk.pop("variant", None)
    blk.update(choice)
    out["native"] = blk
    return out


def _music_engine_changes(configured: str, chosen: str) -> bool:
    """Whether the music DiT *chosen* runs on another engine than *configured*."""
    from localm.media.acestep_v1 import choice as v1
    return configured.strip() != chosen.strip() and v1.is_v1(configured) != v1.is_v1(chosen)


def check_request(native_models: Optional[dict], loras: Optional[list],
                  media: str) -> tuple[dict, list]:
    """Validate a request's choices; a bad one is a 400, and so is a LoRA stage
    for any *media* but video."""
    try:
        checked = validate_loras(loras)
        if media != "video" and any("stage" in x for x in checked):
            raise ValueError("A LoRA stage (high or low noise) applies to video only.")
        return validate_choice(native_models, media), checked
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def music_options(reg: Optional[dict] = None, st15: Optional[list] = None) -> dict:
    """``{component: [{"name", "file"}]}``: the registered GGUFs whose recorded
    architecture is that ACE-Step 1.5 component's, plus the ACE-Step v1 models with
    ``"engine": "acestep-v1"``: all-in-one checkpoints (``"whole": True``) and transformers
    under ``dit`` (a transformer whose other parts are not all found carries
    ``missing``, their labels),
    the UMT5 text encoders, DCAE autoencoders and vocoders under ``text_encoder``,
    ``vae`` and ``vocoder``. An ACE-Step 1.5 ``dit`` carries ``turbo``: whether it is a
    turbo model, None when nothing says."""
    from localm.media.koboldcpp.models import ARCHITECTURES
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    from localm.media.acestep_v1 import choice as v1
    from localm.media.acestep_v1 import parts as v1_parts
    out: dict = {c: [] for c in MUSIC_KEYS}
    out["dit"].extend({"name": row["name"], "file": row["file"], "engine": v1.PICKER_ENGINE,
                       "whole": True}
                      for row in v1.listed_checkpoints(reg))
    checkpoints = {row["name"] for row in out["dit"]}
    for row in v1.listed_transformers(reg):
        if row["name"] in checkpoints:
            continue
        item = {"name": row["name"], "file": row["file"], "engine": v1.PICKER_ENGINE}
        try:
            found = v1_parts.resolve(Path(row["path"]), {}, reg)
        except ValueError:
            found = None
        if found is not None and found.missing:
            item["missing"] = [v1_parts.LABELS[m] for m in found.missing]
        out["dit"].append(item)
    for slot, role in v1_parts.SLOT_ROLES.items():
        out[slot].extend({"name": name, "file": _file_name(str(path)), "engine": v1.PICKER_ENGINE}
                         for name, path in v1_parts.registered_parts(reg, role)
                         if v1.checkpoint_path(reg.get(name)) is None)
    for name, entry in sorted(reg.items()):
        if not isinstance(entry, dict):
            continue
        arch = entry.get("architecture")
        for comp, want in ARCHITECTURES.items():
            if arch == want:
                row = {"name": name, "file": _file_name(str(entry.get("path") or ""))}
                if comp == "dit":
                    row["turbo"] = _is_turbo(name)
                out[comp].append(row)
    for name, path, reason, extra in (_safetensors_15(reg) if st15 is None else st15):
        if reason is None:
            out["dit"].append({"name": name, "file": _file_name(str(path)), "convert": True,
                               **extra})
    return out


def _is_turbo(value: str, variant: str = "") -> Optional[bool]:
    """Whether the ACE-Step 1.5 model *value* (a registered name or a path) is a turbo model:
    a GGUF by ``sampling.is_turbo``, a ``.safetensors`` one by its config.json or the
    *variant* chosen for it. None when nothing says, and for a network path, which is not
    read."""
    from localm.media.koboldcpp import convert15, models, sampling
    source = models.safetensors_dit(value)
    if source is not None:
        try:
            tensors, prefix = convert15.plan(source)
            cfg, _where = convert15.config_for(
                source, value, {prefix + k: v for k, v in tensors.items()}, prefix,
                variant or None)
            return bool(cfg.get("is_turbo"))
        except convert15.ConvertError:
            return None
    path = models.resolve_path(value)
    return None if path is None else sampling.is_turbo(path, value)


def _safetensors_15(reg: dict) -> list:
    """``[(name, path, reason, extra)]``: the registered ACE-Step 1.5 DiTs stored as
    ``.safetensors`` (a file or an official folder), *reason* None when the native
    backend converts them to its GGUF, else why it cannot; *extra* is
    ``{"variant_needed": True, "variant_guess": ...}`` when no config.json says turbo or
    base (the guess from the names, or None), else ``{"turbo": bool}``. LoRAs, GGUF files and network
    paths are not read."""
    from localm.media.koboldcpp import convert15
    from localm.media.sdcpp import families
    from localm.pathsafe import is_unc_or_device_path
    out = []
    for name, entry in sorted(reg.items()):
        if not isinstance(entry, dict) or entry.get("model_type") == "lora":
            continue
        raw = families.entry_path(entry) or ""
        if not raw or Path(raw).suffix.lower() == ".gguf" or is_unc_or_device_path(raw):
            continue
        if convert15.dit_prefix(raw) is None:
            info = families.music_entry(entry)
            if info is not None and info.detail.get("acestep") == "1.5":
                out.append((name, Path(raw), "its ACE-Step 1.5 diffusion model tensors cannot "
                                             "be read from the file", {}))
            continue
        try:
            tensors, prefix = convert15.plan(raw)
            cfg, _where = convert15.config_for(
                raw, name, {prefix + k: v for k, v in tensors.items()}, prefix)
            out.append((name, Path(raw), None, {"turbo": bool(cfg.get("is_turbo"))}))
        except convert15.VariantNeeded as e:
            out.append((name, Path(raw), None,
                        {"variant_needed": True, "variant_guess": e.guess}))
        except convert15.ConvertError as e:
            out.append((name, Path(raw), str(e), {}))
    return out


def _file_name(raw: str) -> str:
    return raw.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def unsupported_music(reg: Optional[dict] = None, st15: Optional[list] = None) -> list:
    """``[{"name", "file", "reason"}]``: registered ACE-Step 1.5 DiTs stored as
    ``.safetensors`` that the native backend cannot convert to its GGUF, each with the
    exact reason, so the picker can say why they are not offered. Every other ACE-Step
    file is offered (``music_options``)."""
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    return [{"name": name, "file": _file_name(str(path)), "reason": reason}
            for name, path, reason, _extra in (_safetensors_15(reg) if st15 is None else st15)
            if reason is not None]


def make_music_router(plugin_backend) -> APIRouter:
    """``GET /api/music/native-models``: ``{"components", "unsupported",
    "current", "current_engine", "current_kind"}`` - the registered files for each
    ACE-Step component (``music_options``), the registered music checkpoints the
    native backend cannot run with a reason (``unsupported_music``), the settings'
    current choice (file names only), the engine that choice runs on
    (``"acestep-v1"`` or ``""``, whatever way the setting names the file) and its kind
    (``"checkpoint"``, ``"parts"`` or ``""``); ``current_missing`` lists the parts an
    ACE-Step v1 transformer in the settings lacks, ``current_convert`` is set when the
    settings name an ACE-Step 1.5 DiT stored as ``.safetensors``, ``current_variant`` is
    the settings' turbo or base choice for one without its config.json; ``values`` are the
    steps, CFG and shift of a ``turbo`` and of a ``base`` model, and ``current_turbo`` says
    which of the two the settings' ACE-Step 1.5 model (or the default one) is."""
    router = APIRouter()

    @router.get("/api/music/native-models")
    async def music_native_models():
        from localm.inference._threadpool_timeout import (
            ThreadCallTimeout, run_in_threadpool_bounded,
        )

        def _read():
            from localm.config import load_config
            from localm.media.koboldcpp.models import shown_name
            s = plugin_backend.settings(load_config())
            blk = s.get("native") if isinstance(s.get("native"), dict) else {}
            from localm.config import load_registry
            from localm.media.acestep_v1 import choice as v1
            reg = load_registry()
            dit = str(blk.get("dit") or "")
            kind = ("checkpoint" if v1.checkpoint_for(dit, reg) is not None
                    else "parts" if v1.transformer_for(dit, reg) is not None else "")
            st15 = _safetensors_15(reg)
            out = {"components": music_options(reg, st15),
                   "unsupported": unsupported_music(reg, st15),
                   "current": {k: shown_name(str(blk.get(k) or "")) for k in MUSIC_KEYS},
                   "current_engine": v1.PICKER_ENGINE if kind else "",
                   "current_kind": kind}
            from localm.media.koboldcpp import sampling
            out["values"] = {"turbo": sampling.values_for(True), "base": sampling.values_for(False)}
            if not kind:
                out["current_turbo"] = (True if not dit
                                        else _is_turbo(dit, str(blk.get("variant") or "")))
            if str(blk.get("variant") or "") in MUSIC_VARIANTS:
                out["current_variant"] = str(blk["variant"])
            if kind == "parts":
                from localm.media.acestep_v1 import parts as v1_parts
                try:
                    found = v1.job_source(blk, reg)
                except ValueError:
                    found = None
                if found is not None and found.missing:
                    out["current_missing"] = [v1_parts.LABELS[m] for m in found.missing]
            elif dit and any(row.get("convert") and row["name"] == dit
                             for row in out["components"]["dit"]):
                out["current_convert"] = True
            return out
        try:
            return await run_in_threadpool_bounded(_read, timeout=30.0)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Reading the native models timed out: {e}") from e

    return router


def make_router(media: str, prefix: str, plugin_backend) -> APIRouter:
    """``GET /api/<prefix>/native-models``: the picker options for *media*
    (``pairing.native_options``), the settings' current choice, and a preview
    (``pairing.preview``) of what a job would load for the model and slots in
    the query string (or the settings when the query names no model); a backend's
    ``preview_high_noise`` hook adds the video high-noise model as its own
    component, apart from the companion slots. For a
    caller other than the local operator every string in the response is
    path-scrubbed (``http_server.path_formatter``)."""
    router = APIRouter()

    @router.get(f"/api/{prefix}/native-models")
    async def native_models(request: Request):
        from localm.inference._threadpool_timeout import (
            ThreadCallTimeout, run_in_threadpool_bounded,
        )
        keys = media_keys(media)
        query = {k: v for k, v in request.query_params.items() if k in keys}
        try:
            query = validate_choice(query, media)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

        def _read():
            from localm.config import load_config
            from localm.media.sdcpp import pairing
            from localm.media.sdcpp.files import display_name
            s = plugin_backend.settings(load_config())
            blk = s.get("native") if isinstance(s.get("native"), dict) else {}
            configured = {k: str(blk.get(k) or "").strip() for k in keys}
            cands = pairing.registry_candidates()
            other_model = "model" in query and query["model"] != configured["model"]
            picked = {k: query.get(k, "" if other_model and k != "model" else configured[k])
                      for k in keys}
            model = picked.pop("model", "")
            high_hook = getattr(plugin_backend, "preview_high_noise", None)
            high = picked.pop("high_noise_model", "") if high_hook is not None else ""
            recommended = getattr(plugin_backend, "recommended_defaults", None)
            preview = (pairing.preview(media, model, picked, cands,
                                       recommended() if recommended else None)
                       if model else None)
            if preview and high and high_hook is not None:
                part = high_hook(model, high)
                preview["components"]["high_noise_model"] = part["component"]
                preview["notes"] = list(preview["notes"]) + part["notes"]
                preview["defaults"] = part.get("defaults") or preview["defaults"]
            if preview and preview["defaults"]:
                for key in ("steps", "cfg_scale", "flow_shift"):
                    if key in preview["defaults"] and blk.get(key) is not None:
                        preview["defaults"][key] = blk[key]
            out = pairing.native_options(
                media, cands, family=preview["family"] if preview else None,
                variant=preview["variant"] if preview else None)
            out["sampling"] = sampling_options()
            if media == "image":
                out["upscalers"] = upscaler_options()
            out["current"] = {k: display_name(v) if v else "" for k, v in configured.items()}
            if preview:
                from localm.media import native_offer
                preview["offer"] = native_offer.from_pairing(preview.get("missing") or [])
            out["preview"] = preview
            return out
        from localm.inference.http_server import path_formatter
        from localm.pathscrub import map_strings
        try:
            out = await run_in_threadpool_bounded(_read, timeout=30.0)
            show = path_formatter(request)
            return out if show is str else map_strings(out, show)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Reading the native models timed out: {e}") from e

    return router
