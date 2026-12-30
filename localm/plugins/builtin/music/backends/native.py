# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native music backend: ACE-Step 1.5 through the managed KoboldCpp runtime, and
ACE-Step v1 through localm's own torch worker.

Implements the media backend seam (``ensure_available`` / ``free_vram`` /
``generate``) plus ``refusal`` (inputs only ComfyUI can honour), ``status`` (what
it would use, for the GUI) and ``vram_estimate_bytes``. The settings dict comes
from the music plugin's ``backend.settings``; this module reads its ``native``
block (model files, runtime, planner, low-VRAM mode).
"""

from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from typing import Optional

OUTPUT_SUFFIX = ".wav"
SUPPORTS_STEPS = True
SUPPORTS_JOB_OPTIONS = True


def _native(s: dict) -> dict:
    blk = s.get("native")
    return blk if isinstance(blk, dict) else {}


def _v1_source(s: dict):
    """The ``choice.JobSource`` of the job's chosen DiT when it is ACE-Step v1 (an
    all-in-one checkpoint, or a transformer with its parts), else None. Raises
    ``ValueError`` when a part slot names a file of another part."""
    from localm.media.acestep_v1 import choice
    return choice.job_source(_native(s))


def v1_loadable(s: dict) -> bool:
    """Whether the job's chosen DiT is ACE-Step v1 with every part found."""
    try:
        found = _v1_source(s)
    except ValueError:
        return False
    return found is not None and found.source is not None


def _engine(s: dict) -> str:
    """"acestep_v1" when the job's chosen DiT is an ACE-Step v1 checkpoint or transformer,
    else "koboldcpp"."""
    from localm.media.acestep_v1 import choice
    return "acestep_v1" if choice.is_v1(str(_native(s).get("dit") or "")) else "koboldcpp"


def refusal(*, model_overrides=None, sampler_name=None, scheduler=None,
            lyrics_strength=None, s: Optional[dict] = None, acestep_v1=None,
            steps=None, cfg=None, shift=None, duration_seconds=None, lyrics=None,
            **_ignored) -> Optional[str]:
    """Why the native backend cannot honour a request with these inputs, or
    None. Checked before any download, VRAM handover or load; for an ACE-Step v1
    job that includes the Python packages the *lyrics* need and their length. *s* (the job's
    settings) lets the ACE-Step v1 engine, which applies the lyrics strength and
    the euler, heun and pingpong samplers, accept them."""
    if model_overrides:
        return ("Workflow model choices apply to ComfyUI. The native backend uses "
                "the models set in Settings > Media > Music.")
    v1 = s is not None and _engine(s) == "acestep_v1"
    if acestep_v1 is not None and not v1:
        return ("The ACE-Step v1 options apply when an ACE-Step v1 model is chosen as "
                "the diffusion model.")
    if v1:
        from localm.media.acestep_v1 import V1Error, options
        if sampler_name is not None and sampler_name not in options.SCHEDULERS:
            return (f"ACE-Step v1 samplers are {', '.join(options.SCHEDULERS)}; "
                    f"'{sampler_name}' is not one of them.")
        if scheduler is not None:
            return ("ACE-Step v1 has no separate sigma scheduler: its sampler setting picks "
                    f"{', '.join(options.SCHEDULERS)}. Leave the scheduler unset.")
        from localm.media.acestep_v1 import constants
        low, high = constants.MIN_DURATION_S, constants.MAX_DURATION_S
        if duration_seconds is not None and not low <= float(duration_seconds) <= high:
            return (f"ACE-Step v1 makes songs from {low:g} to {high:g} seconds; "
                    f"{float(duration_seconds):g} seconds was requested")
        chosen = {"steps": steps, "guidance": cfg, "shift": shift, "lyrics_strength": lyrics_strength,
                  "scheduler": sampler_name, **(acestep_v1 or {})}
        try:
            options.SamplerOptions.from_dict(chosen)
            from localm.media.acestep_v1 import runner, text
            runner.check_dependencies(lyrics=lyrics)
            text.check_lyrics(lyrics or "")
            found = None if s is None else _v1_source(s)
            if found is not None and found.source is not None:
                from localm.media.acestep_v1 import weights
                weights.check_checkpoint(found.source)
        except V1Error as e:
            return str(e)
        except ValueError as e:
            return str(e)
        return None
    if s is not None and str(_native(s).get("vocoder") or "").strip():
        return ("The vocoder slot applies to an ACE-Step v1 transformer; ACE-Step 1.5 decodes "
                "with its VAE. Clear the vocoder choice.")
    named = [n for n, v in (("sampler", sampler_name), ("scheduler", scheduler),
                            ("lyrics strength", lyrics_strength)) if v is not None]
    if named:
        if len(named) == 1:
            what = f"The {named[0]} setting applies"
        else:
            what = f"The {', '.join(named[:-1])} and {named[-1]} settings apply"
        return (f"{what} to the ComfyUI workflow only; leave "
                f"{'it' if len(named) == 1 else 'them'} unset or use the ComfyUI backend.")
    return None


def on_processor(s: dict) -> bool:
    """Whether a job of settings *s* runs on the processor: ACE-Step v1 without a GPU build of PyTorch
    or with a ``cpu_reason``, else the first KoboldCpp build to try is the CPU one. Starts nothing."""
    if _engine(s) == "acestep_v1":
        from localm.media.acestep_v1 import runner
        return bool(s.get("cpu_reason")) or runner.torch_build_has_gpu() is False
    from localm.media.koboldcpp import music
    try:
        return music.backend_order(s.get("native_runtime") or "auto")[0] == "cpu"
    except music.NativeMusicError:
        return False


def ensure_available(s: dict, on_progress=None) -> tuple[bool, str]:
    """Check the model files are present, then install the runtime when
    needed. Default models are never downloaded here: a missing one fails with
    how to get it."""
    from localm.media.koboldcpp import music, pins
    say = on_progress or (lambda _m: None)
    if _engine(s) == "acestep_v1":
        from localm.media.acestep_v1 import V1Error, parts, runner
        try:
            runner.check_dependencies()
            found = _v1_source(s)
        except V1Error as e:
            return False, f"Native music generation is not available: {e}"
        except ValueError as e:
            return False, f"Native music generation is not available: {e}"
        if found is not None and found.source is None:
            return False, ("Native music generation is not available: "
                           + parts.missing_text(found.missing))
        reason = s.get("cpu_reason")
        if reason:
            say(f"ACE-Step v1 will run on the CPU because {reason}: expect a song to take many "
                "minutes and a large amount of system memory (the job log gives the figure before "
                "the model loads); a loaded chat model stays loaded.")
        return True, "Native music runtime ready (ACE-Step v1, torch)."
    try:
        backend, _models = music.prepare(_native(s), s.get("native_runtime") or "auto",
                                         plan=bool(s.get("plan", True)), on_progress=say)
    except music.Cancelled:
        return False, "Cancelled."
    except (music.ProvisionError, music.ModelError, music.NativeMusicError) as e:
        return False, f"Native music generation is not available: {e}"
    return True, f"Native music runtime ready (KoboldCpp {pins.VERSION}, {backend})."


def free_vram(s: dict) -> bool:
    """Stop both music engines (the KoboldCpp server and the ACE-Step v1 worker);
    process exit returns all of their VRAM."""
    from localm.media.acestep_v1 import shared as v1_shared
    from localm.media.koboldcpp import server
    server.stop()
    return v1_shared.free()


def _model_paths(s: dict) -> dict:
    """component -> file for every component the job would load, without
    pulling; a component that is not available yet is absent. An ACE-Step 1.5 DiT
    as ``.safetensors`` stands as its GGUF conversion, or before that as its largest
    safetensors file."""
    from localm.media.koboldcpp import convert15
    from localm.media.koboldcpp.models import (COMPONENTS, find_default, resolve_path,
                                               safetensors_dit)
    blk = _native(s)
    found = {}
    for comp in COMPONENTS:
        if comp == "lm" and not s.get("plan", True):
            continue
        configured = str(blk.get(comp) or "").strip()
        source = safetensors_dit(configured) if comp == "dit" else None
        if source is not None:
            p = convert15.converted(source) or max(convert15.shard_files(source),
                                                   key=lambda f: f.stat().st_size)
        else:
            p = resolve_path(configured) if configured else find_default(comp)
        if p is not None:
            found[comp] = p
    return found


def cpu_reason(s: dict) -> Optional[str]:
    """Why an ACE-Step v1 job of settings *s* will run on the CPU, or None when it will use a
    GPU: the installed PyTorch has neither CUDA nor ROCm support, localm detects no GPU, or
    PyTorch in the ACE-Step v1 worker sees none. Reads PyTorch's ``version.py`` and the last
    GPU reading, then asks the worker (starting it); this process imports nothing heavy."""
    from localm.media.acestep_v1 import runner
    if runner.torch_build_has_gpu() is False:
        return "the installed PyTorch has neither CUDA nor ROCm support"
    try:
        from localm.discover import vram_capacity
        capacity = vram_capacity()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(capacity, dict) and capacity.get("total") == 0:
        return "no GPU was detected on this machine"
    from localm.media.acestep_v1 import shared as v1_shared
    from localm.discover import media_card
    return v1_shared.runtime_cpu_reason(media_card)


def held(s: dict) -> Optional[tuple]:
    """``(card, bytes)`` of what the job's engine holds on the card the job runs on, or None. An
    ACE-Step v1 job of another checkpoint chooses its card anew."""
    if _engine(s) == "acestep_v1":
        from localm.media.acestep_v1.shared import runner
        try:
            found = _v1_source(s)
        except ValueError:
            return None
        return runner.held() if found is not None and found.source == runner.source else None
    from localm.media.koboldcpp import server
    return server.held()


def vram_estimate_bytes(s: dict) -> int:
    """Peak VRAM estimate for the model files the job would load, or for the
    default set when they are not downloaded yet."""
    try:
        found = _v1_source(s)
    except ValueError:
        found = None
    if found is not None and found.source is not None:
        if cpu_reason(s):
            return 0
        from localm.media.acestep_v1 import engine, parts
        return engine.estimate_bytes(parts.source_bytes(found.source))
    from localm.media.koboldcpp.models import _OVERHEAD_WITH_LM, _OVERHEAD_WITHOUT_LM
    from localm.media.koboldcpp.models import estimate_bytes
    from localm.media.koboldcpp.server import ModelSet
    plan = bool(s.get("plan", True))
    paths = _model_paths(s)
    needed = {"text_encoder", "dit", "vae"} | ({"lm"} if plan else set())
    if needed <= set(paths):
        return estimate_bytes(ModelSet(text_encoder=str(paths["text_encoder"]),
                                       dit=str(paths["dit"]), vae=str(paths["vae"]),
                                       lm=str(paths["lm"]) if plan else None))
    from localm.media.koboldcpp.models import DEFAULT_SIZES
    default_files = sum(v for k, v in DEFAULT_SIZES.items() if plan or k != "lm")
    return default_files + (_OVERHEAD_WITH_LM if plan else _OVERHEAD_WITHOUT_LM)


def status(s: dict) -> dict:
    """What the native backend would use, without installing, pulling or
    loading anything: ``runtime`` (the configured choice and the installed
    build, if any), ``models`` (component -> registry name or file name, or
    None when not downloaded) and ``missing`` (the components a job would pull
    first, each with its download spec)."""
    if _engine(s) == "acestep_v1":
        from localm.media.acestep_v1 import V1Error, parts, runner
        try:
            runner.check_dependencies()
            installed = True
        except V1Error:
            installed = False
        try:
            found = _v1_source(s)
        except ValueError:
            found = None
        missing = parts.offer_entries(found.missing) if found is not None and found.missing else []
        shown = str(_native(s).get("dit") or "")
        out = {"runtime": {"engine": "acestep-v1", "installed": installed},
               "models": {"dit": shown}, "missing": missing}
        if found is not None and found.missing:
            out["missing_parts"] = [parts.LABELS[m] for m in found.missing]
        return out
    from localm.media.koboldcpp import models, runtime
    from localm.media.koboldcpp.music import NativeMusicError, backend_order
    choice = s.get("native_runtime") or "auto"
    try:
        backend = backend_order(choice)[0]
        build = runtime.build_for(backend)
        installed = runtime.installed(build) is not None
    except (NativeMusicError, runtime.ProvisionError):
        backend, build, installed = None, None, False
    paths = _model_paths(s)
    shown, missing = {}, []
    blk = _native(s)
    for comp in models.COMPONENTS:
        if comp == "lm" and not s.get("plan", True):
            continue
        p = paths.get(comp)
        shown[comp] = (models.shown_name(str(blk.get(comp))) if blk.get(comp) else p.name) \
            if p else None
        if p is None and not str(blk.get(comp) or "").strip():
            spec, name = models.default_pull(comp)
            missing.append({"component": comp, "file": models.DEFAULT_FILES[comp],
                            "repo": models.DEFAULT_REPO, "spec": spec, "name": name,
                            "size_bytes": models.DEFAULT_SIZES[comp],
                            "sha256": models.DEFAULT_SHA256[comp],
                            "model_type": models.REGISTRY_TYPES[comp]})
    return {"runtime": {"choice": choice, "backend": backend, "build": build,
                        "installed": installed},
            "models": shown, "missing": missing}


def generate(s: dict, tags: str, out_path: Path, **kwargs) -> tuple[bool, str]:
    """Generate one track into *out_path* (a WAV); see ``_generate``. Never
    raises: an unexpected error becomes ``(False, message)``."""
    try:
        return _generate(s, tags, out_path, **kwargs)
    except Exception as e:  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("native music generation failed: %s: %s", type(e).__name__, e)
        return False, f"Native music generation failed: {type(e).__name__}: {e}"


def _generate(s: dict, tags: str, out_path: Path, *, self_url: Optional[str] = "",
              instance_token: Optional[str] = None, write_sidecar: bool = True,
              on_progress=None, lyrics: Optional[str] = None,
              duration_seconds: float = 120.0, swap: bool = False, cancel_check=None,
              seed: Optional[int] = None, steps: Optional[int] = None,
              cfg: Optional[float] = None, shift: Optional[float] = None,
              **kwargs) -> tuple[bool, str]:
    """Generate one track into *out_path* (a WAV). Returns (ok, message).

    *swap* asks the localm server at *self_url* to unload its chat model first
    (authenticated with *instance_token* in open mode); without *self_url* the
    job only says the chat model is still loaded."""
    from localm.media.koboldcpp import music
    say = on_progress or (lambda _m: None)
    refused = refusal(s=s, **kwargs)
    if refused:
        return False, refused
    if swap and self_url:
        from localm.media.comfy_client import _localm_unload
        say("Freeing VRAM: unloading the chat model...")
        _localm_unload(self_url, instance_token, media=False, on_failure=say, label="music")
    elif swap:
        say("The chat model could not be unloaded first; the native runtime may not "
            "fit in the remaining VRAM.")
    if seed is None or seed <= 0:
        seed = secrets.randbelow(2 ** 31 - 2) + 1
    if _engine(s) == "acestep_v1":
        return _generate_v1(s, tags, out_path, lyrics=lyrics, duration_seconds=duration_seconds,
                            seed=seed, steps=steps, cfg=cfg, shift=shift,
                            lyrics_strength=kwargs.get("lyrics_strength"),
                            sampler_name=kwargs.get("sampler_name"),
                            acestep_v1=kwargs.get("acestep_v1"),
                            write_sidecar=write_sidecar, on_progress=say,
                            cancel_check=cancel_check)
    instrumental = not (lyrics or "").strip()
    request = {
        "caption": tags,
        "lyrics": "[Instrumental]" if instrumental else lyrics,
        "instrumental": instrumental,
        "duration": float(duration_seconds),
        "seed": int(seed),
        "stereo": True,
    }
    if steps is not None:
        request["inference_steps"] = int(steps)
    if cfg is not None:
        request["guidance_scale"] = float(cfg)
    if shift is not None:
        request["shift"] = float(shift)
    plan = bool(s.get("plan", True))
    t0 = time.monotonic()
    from localm.discover import media_card
    from localm.media.koboldcpp.models import default_names, shown_name
    from localm.media.koboldcpp.sampling import REQUEST_KEYS
    try:
        data, backend = music.generate_wav(
            _native(s), s.get("native_runtime") or "auto", request, plan=plan,
            lowvram=bool(s.get("lowvram")), on_progress=say, cancel_check=cancel_check,
            choose_card=media_card)
    except music.Cancelled:
        return False, "Cancelled."
    except (music.ProvisionError, music.ModelError, music.NativeMusicError,
            music.ServerError) as e:
        return False, f"Native music generation failed: {e}"
    try:
        seconds = music.write_wav(data, out_path)
    except music.ServerError as e:
        return False, f"Native music generation failed: {e}"
    except OSError as e:
        return False, f"The track could not be saved to {out_path}: {e}"
    length = f"{seconds:.1f} s track"
    if plan and abs(seconds - float(duration_seconds)) >= 0.5:
        length += f" (requested {float(duration_seconds):g} s; the planner ended the song there)"
    message = f"Track saved to {out_path} ({length}, seed {seed} - reuse it to reproduce)"
    if not write_sidecar:
        return True, message
    sidecar = {
        "tags": tags,
        "lyrics": None if instrumental else lyrics,
        "duration_seconds": duration_seconds,
        "seed": seed,
        "steps": steps,
        "cfg": cfg,
        "shift": shift,
        "model": shown_name(str(_native(s).get("dit") or "")) or default_names("dit")[0],
        "used": {k: request.get(v) for k, v in REQUEST_KEYS.items()},
        "backend": f"native ({backend})",
        "planner": plan,
        "length_seconds": round(seconds, 2),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return True, message + _save_sidecar(out_path, sidecar)


def _save_sidecar(out_path: Path, sidecar: dict) -> str:
    """Write *sidecar* beside *out_path*; "" on success, else a note saying it failed."""
    try:
        out_path.with_suffix(out_path.suffix + ".json").write_text(
            json.dumps({k: v for k, v in sidecar.items() if v is not None},
                       indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        return (f"\nThe reproducibility sidecar could not be saved ({e}); "
                "the track itself was saved.")
    return ""


def _generate_v1(s: dict, tags: str, out_path: Path, *, lyrics: Optional[str],
                 duration_seconds: float, seed: int, steps: Optional[int],
                 cfg: Optional[float], shift: Optional[float],
                 lyrics_strength: Optional[float], sampler_name: Optional[str],
                 acestep_v1: Optional[dict], write_sidecar: bool, on_progress,
                 cancel_check) -> tuple[bool, str]:
    """Generate one track with the ACE-Step v1 torch worker into *out_path*."""
    from localm.discover import media_card
    from localm.media.acestep_v1 import V1BudgetRefused, V1Cancelled, V1Error, shared
    from localm.media.acestep_v1.options import SamplerOptions
    from localm.media.acestep_v1 import parts as v1_parts
    try:
        found = _v1_source(s)
    except ValueError as e:
        return False, f"Native music generation failed: {e}"
    if found is None:
        return False, "The ACE-Step v1 model is no longer registered or readable."
    if found.source is None:
        return False, "Native music generation failed: " + v1_parts.missing_text(found.missing)
    if isinstance(found.source, dict):
        on_progress("ACE-Step v1 from its parts: " + ", ".join(
            f"{v1_parts.LABELS[role]} {found.source[role]}"
            for role in ("dit", "umt5", "tokenizer", "dcae", "vocoder")))
    instrumental = not (lyrics or "").strip()
    if _native(s).get("plan") is True:
        on_progress("ACE-Step v1 has no planner; the song is made from the tags and lyrics alone.")
    chosen = {"steps": steps, "guidance": cfg, "shift": shift, "lyrics_strength": lyrics_strength,
              "scheduler": sampler_name, **(acestep_v1 or {})}
    try:
        sampling = SamplerOptions.from_dict(chosen)
    except V1Error as e:
        return False, f"Native music generation failed: {e}"
    ignored = sampling.ignored_notes({k: v for k, v in chosen.items() if v is not None}, instrumental)
    for note in ignored.values():
        on_progress(note)
    request = {"tags": tags, "lyrics": "" if instrumental else lyrics,
               "duration": float(duration_seconds), "seed": int(seed),
               "options": sampling.as_dict()}
    last = {"stage": None, "pct": -1}

    def on_event(msg) -> None:
        kind, data = msg[0], msg[1]
        if kind == "log":
            on_progress(str(data))
        elif kind == "progress" and data.get("total"):
            pct = int(100 * data["done"] / data["total"])
            if data["stage"] != last["stage"] or pct >= last["pct"] + 10 or pct == 100:
                last.update(stage=data["stage"], pct=pct)
                on_progress(f"{data['stage'].capitalize()}: {pct}%")

    t0 = time.monotonic()
    try:
        from localm.sysstats import commit_available
        commit_bytes = commit_available()
        with shared.lock:
            cancelled = False
            try:
                info = shared.runner.generate(
                    found.source, request, str(out_path), on_event=on_event,
                    cancel_check=cancel_check, choose_card=media_card,
                    commit_bytes=commit_bytes)
            except V1Cancelled:
                cancelled = True
                raise
            finally:
                shared.after_job(cancelled)
    except V1Cancelled:
        return False, "Cancelled."
    except (V1BudgetRefused, V1Error) as e:
        return False, f"Native music generation failed: {e}"
    on_cpu = info.get("device") == "cpu"
    message = (f"Track saved to {out_path} ({info['seconds']:.1f} s track, seed {seed} - "
               "reuse it to reproduce)" + (" (made on the CPU: no GPU was available)" if on_cpu else ""))
    notes = list(ignored.values())
    if info.get("tags_cut"):
        notes.append("The tags were longer than 256 tokens; the part after the 256th was not used.")
    if notes:
        message += " Note: " + " ".join(notes)
    if not write_sidecar:
        return True, message
    sidecar = {"tags": tags, "lyrics": None if instrumental else lyrics,
               "duration_seconds": duration_seconds, "seed": seed, "steps": sampling.steps,
               "cfg": sampling.guidance, "shift": sampling.shift,
               "lyrics_strength": sampling.lyrics_strength,
               "acestep_v1": sampling.as_dict(), "backend": "native (acestep-v1 torch)",
               "device": info.get("device"),
               "ignored_inputs": ignored, "tags_cut": bool(info.get("tags_cut")),
               "length_seconds": round(float(info["seconds"]), 2),
               "elapsed_seconds": round(time.monotonic() - t0, 1),
               "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return True, message + _save_sidecar(out_path, sidecar)
