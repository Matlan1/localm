# SPDX-License-Identifier: AGPL-3.0-or-later
"""The graphics cards one engine process sees.

The parent chooses the cards of a load (:func:`chosen_card`, :func:`small_model_cards`) and says
how the engine process is shown them and no other one (:func:`shown`); the process narrows itself
to them as its first act (:func:`enter`). Inside it the cards count from 0, in the order given."""

from __future__ import annotations

import os
import sys
from typing import Optional

from localm.debuglog import logger

_entered = False


def _entries(name: str) -> list:
    return [e.strip() for e in os.environ.get(name, "").split(",") if e.strip()]


def _variable(devices: list) -> Optional[tuple]:
    """``(variable, the cards it shows now or [] for all, each device's place among them, a variable to
    remove or None)`` for the installed llama.cpp runtime, None when it reads none (Vulkan, SYCL, Metal) or
    a device's place is not known."""
    from localm import discover
    names = discover._native_backend_ggml_names()
    if any("cuda" in n for n in names):
        from localm.card_code import answer
        found = answer(discover._llama_engine(), ask=True)
        now = found["show"].split(",") if found.get("unfit") else _entries("CUDA_VISIBLE_DEVICES")
        return "CUDA_VISIBLE_DEVICES", now, [d["slot"] for d in devices], None
    if any("hip" in n for n in names) and not any(d.get("own_number") for d in devices):
        source = "HIP_VISIBLE_DEVICES" if _entries("HIP_VISIBLE_DEVICES") else "CUDA_VISIBLE_DEVICES"
        return ("HIP_VISIBLE_DEVICES", _entries(source), [d["index"] for d in devices],
                None if source == "HIP_VISIBLE_DEVICES" else source)
    return None


def shown(devices: list) -> tuple[list, Optional[dict]]:
    """*devices* (``discover.gguf_split_devices`` entries, with their ``units``) as the engine process
    counts them, and the environment :func:`enter` gives it: each card by its place in the value this
    process has, None as a value for a variable to remove. Where the cards cannot be named that way
    the devices come back as they are, with None."""
    found = _variable(devices)
    if found is None:
        return devices, None
    variable, now, places, drop = found
    if now and max(places) >= len(now):
        logger.warning("%s=%s has no entry for each card of this load (%s); the engine sees every card",
                       variable, ",".join(now), places)
        return devices, None
    env = {variable: ",".join(now[p] if now else str(p) for p in places)}
    if drop:
        env[drop] = None
    return [{**d, "slot": k} for k, d in enumerate(devices)], env


def enter(env: Optional[dict]) -> None:
    """Show this process only the cards of *env* (:func:`shown`; None: nothing is changed). Raises
    RuntimeError when PyTorch or the llama.cpp runtime is loaded already: they no longer read it."""
    global _entered
    if not env:
        return
    loader = sys.modules.get("localm.inference.backends.llamacpp._loader")
    if "torch" in sys.modules or (loader is not None and loader.native_lib_loaded()):
        raise RuntimeError("the graphics cards of this process cannot be chosen any more: its engine is loaded")
    for name, value in env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _entered = True
    logger.debug("cards shown to this process: %s", env)


def entered() -> bool:
    """Whether :func:`enter` narrowed this process."""
    return _entered


def chosen_card(config: Optional[dict] = None, gpus: Optional[list] = None) -> Optional[dict]:
    """The ``discover.gguf_split_devices`` entry of the only card in gpu_split_indices, None when
    another number of cards is chosen or the card cannot be matched. Raises GpuSplitConfigError for
    graphics inside the processor. Blocks."""
    from localm import config as saved
    from localm.discover import gguf_split_devices, llama_settings
    split = llama_settings(config if config is not None else saved.load_config(), gpus).get("gpu_split_indices")
    if not isinstance(split, (list, tuple)) or len(split) != 1:
        return None
    devices, reason = gguf_split_devices(config, gpus=gpus, wait_for_inflight=True, least=1)
    if not devices:
        logger.info("gpu_split_indices=%r: the card is not matched (%s)", split, reason)
        return None
    return devices[0]


def small_model_cards(need: int, config: Optional[dict] = None) -> Optional[list]:
    """The cards of a model that needs *need* bytes and is not divided while one card holds it
    (search model, reranker, speech), as ``discover.gguf_split_devices`` entries with their ``units``:
    main_gpu_index when it holds the model, else the card with the most free memory; every allowed card,
    by its free memory, when none holds it alone. Allowed are the cards of gpu_split_indices, else
    main_gpu_index, else all. None on a computer with one card and when the cards cannot be matched.
    Raises GpuSplitConfigError for graphics inside the processor. Blocks."""
    from localm import config as saved
    from localm.discover import gguf_split_devices, llama_settings
    cfg = llama_settings(config if config is not None else saved.load_config())
    main = cfg.get("main_gpu_index")
    if not cfg.get("gpu_split_indices") and main is not None:
        cfg = dict(cfg, gpu_split_indices=[main], gpu_split_ratios=None)
    devices, reason = gguf_split_devices(cfg, wait_for_inflight=True, least=1)
    if not devices:
        logger.debug("small model: the cards are not matched (%s)", reason)
        return None
    best = max(devices, key=lambda d: d["free"])
    lead = next((d for d in devices if d["index"] == main), best)
    one = lead if lead["free"] >= need else best
    if one["free"] >= need or len(devices) == 1:
        return [{**one, "units": 1}]
    return [{**d, "units": max(1, d["free"] >> 20)} for d in devices]


def names(devices: list) -> str:
    """*devices* for a log line: ``GPU 1 (RTX A4000), GPU 3 (RTX A4000)``."""
    return ", ".join(f"GPU {d['index']} ({d['name']})" for d in devices)
