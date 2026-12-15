# SPDX-License-Identifier: AGPL-3.0-or-later
"""One ACE-Step v1 generation: condition, sample, decode, write a 48 kHz WAV.

Runs inside the worker process; torch is imported inside the functions that need it.
"""

import math
import os
import time
import wave

from . import V1BudgetRefused, V1Error, constants, decode, sampler, text
from .options import SamplerOptions

GIB = 1024 ** 3
SAMPLING_ACTIVATIONS_BYTES = GIB


def estimate_bytes(checkpoint_bytes: int) -> int:
    """Free VRAM a job needs: the checkpoint's weights, the smallest decode call (window plus context) and
    the sampling activations."""
    call = constants.MIN_WINDOW + 2 * constants.DCAE_OVERLAP
    return checkpoint_bytes + call * constants.DCAE_BYTES_PER_FRAME + SAMPLING_ACTIVATIONS_BYTES


def check_budget(free_bytes: int, needed_bytes: int) -> None:
    """Raise :class:`V1BudgetRefused` naming both sizes when *free_bytes* is below *needed_bytes*."""
    if free_bytes < needed_bytes:
        raise V1BudgetRefused(
            f"ACE-Step v1 needs about {needed_bytes / GIB:.1f} GB of free video memory and the "
            f"card has {free_bytes / GIB:.1f} GB free; close other GPU programs or unload the "
            "chat model, then try again")


def validate_pcm(pcm) -> None:
    """Raise :class:`V1Error` when *pcm* has non-finite samples or is silent."""
    import numpy as np

    if not np.isfinite(pcm).all():
        raise V1Error("ACE-Step v1 produced invalid audio (non-finite samples); nothing was saved")
    if not np.any(pcm):
        raise V1Error("ACE-Step v1 produced silent audio; nothing was saved")


def resample_to_output(pcm, seconds: float):
    """Trim *pcm* (samples, 2) at 44.1 kHz to *seconds* and resample it to 48 kHz."""
    from scipy.signal import resample_poly

    count = round(seconds * constants.RATE)
    out = resample_poly(pcm[:count], constants.RESAMPLE_UP, constants.RESAMPLE_DOWN, axis=0)
    import numpy as np
    return np.clip(out, -1, 1).astype(np.float32, copy=False)


def write_wav(pcm, out_path: str) -> None:
    """Write *pcm* (samples, 2, floats in -1..1) as a 16-bit 48 kHz stereo WAV at *out_path*
    through a ``.part`` file that is renamed when complete."""
    import numpy as np

    part = out_path + ".part"
    data = (np.clip(pcm, -1, 1) * 32767.0).astype("<i2")
    try:
        with wave.open(part, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(constants.OUT_RATE)
            w.writeframes(data.tobytes())
        os.replace(part, out_path)
    finally:
        if os.path.exists(part):
            os.unlink(part)


def run(payload: dict, cache: dict, on_event, cancel_check) -> dict:
    """Generate one song for *payload* and write it to ``payload["out_path"]``.

    *cache* holds the loaded components between jobs (keys ``key`` and ``components``).
    ``on_event(kind, data)`` receives ``("log", str)`` and ``("progress", dict)``;
    ``cancel_check()`` returning true raises :class:`V1Cancelled`. Returns the length and
    timings of the job."""
    import torch

    from .weights import load_components

    started = time.monotonic()
    cuda = torch.cuda.is_available() and payload.get("device") != "cpu"
    device = "cpu"
    if cuda:
        index = payload.get("device_index")
        device = "cuda" if index is None else f"cuda:{index}"
        check_budget(torch.cuda.mem_get_info(torch.device(device))[0] + _cached_bytes(cache),
                     payload["needed_bytes"])
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
        on_event("log", "No GPU is available for ACE-Step v1: running on the CPU, which is slow.")
    low_free = [None]

    def note_free() -> None:
        if cuda:
            free = torch.cuda.mem_get_info(torch.device(device))[0]
            low_free[0] = free if low_free[0] is None else min(low_free[0], free)

    if cuda:
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    key = (payload["model_path"], device, str(dtype))
    if cache.get("key") != key:
        cache.clear()
        if cuda:
            torch.cuda.empty_cache()
        on_event("log", "Loading ACE-Step v1...")
        cache["components"] = load_components(payload["model_path"], device, dtype)
        cache["key"] = key
    components = cache["components"]
    timings = {}
    with torch.inference_mode():
        t = time.monotonic()
        options = SamplerOptions.from_dict(payload.get("options"))
        branches = text.condition(components, payload["tags"], payload["lyrics"], device, options)
        duration = float(payload["duration"])
        frames = sampler.latent_frames(duration)
        generator = torch.Generator(device="cpu").manual_seed(int(payload["seed"]))
        noise = torch.randn(1, 8, 16, frames, generator=generator, device="cpu").to(device, dtype)
        step_generator = torch.Generator(device=device).manual_seed(int(payload["seed"]))
        attention = noise.new_ones(3, frames)
        dit = components.dit
        queries = [attn.to_q for block in dit.transformer_blocks[15:20]
                   for attn in (block.attn, block.cross_attn)]

        def velocity(latent, step, names):
            count = len(names)
            hidden = torch.cat([branches[n][0] for n in names])
            mask = torch.cat([branches[n][1] for n in names])
            weak = queries if options.erg_diffusion and "null" in names else []
            with text.weak_queries(weak, slice(count - 1, count)):
                return dit.decode(latent.expand(count, -1, -1, -1), attention[:count],
                                  hidden, mask, step.expand(count), output_length=frames).sample

        def stepped(done, total):
            note_free()
            on_event("progress", {"stage": "sampling", "done": done, "total": total})

        latent = sampler.sample(velocity, noise, options, on_step=stepped,
                                cancel_check=cancel_check, generator=step_generator)
        timings["sample_s"] = round(time.monotonic() - t, 2)
        t = time.monotonic()
        if cuda:
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(torch.device(device))
            window = decode.window_frames(free, total)
            timings["decode_window"] = window
        else:
            window = frames

        def decoded(done, total):
            note_free()
            on_event("progress", {"stage": "decoding", "done": done, "total": total})

        pcm = decode.decode(latent, components.dcae, components.vocoder, window,
                            constants.DCAE_OVERLAP, on_progress=decoded, cancel_check=cancel_check)
        timings["decode_s"] = round(time.monotonic() - t, 2)
    out = resample_to_output(pcm, duration)
    validate_pcm(out)
    write_wav(out, payload["out_path"])
    if cuda:
        note_free()
        total = torch.cuda.mem_get_info(torch.device(device))[1]
        timings["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(torch.device(device))
        timings["lowest_free_bytes"] = low_free[0]
        timings["device_total_bytes"] = total
        torch.cuda.empty_cache()
    return {"seconds": round(len(out) / constants.OUT_RATE, 2), "device": device,
            "elapsed_s": round(time.monotonic() - started, 1), **timings}


def _cached_bytes(cache: dict) -> int:
    """Bytes the cached components already hold on the card (their weights)."""
    components = cache.get("components")
    if components is None:
        return 0
    import itertools
    return sum(p.numel() * p.element_size()
               for m in (components.dit, components.umt5, components.dcae, components.vocoder)
               for p in itertools.chain(m.parameters(), m.buffers()))
