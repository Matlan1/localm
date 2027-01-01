# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Shared ComfyUI client - generic plumbing for image / video / music generation.

One ComfyUI server, one set of helpers. This module holds everything that is
NOT specific to a single medium's workflow: role-based node resolution, model
preflight against ``/object_info``, the VRAM handoff, server reachability and
launch, and the queue / poll / download transport shared by every generator.

The image, video, and music modules import from here and keep only their own
workflow shaping (which nodes to inject, which output keys to read).
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from localm import cmdline, netpolicy, procs
from localm.http_ssl import verified_urlopen
from localm.media import held
from localm.media.comfy_inputs import (
    MODEL_FILE_EXTS as _MODEL_FILE_EXTS,
    SAMPLER_CLASSES as _SAMPLER_CLASSES,
    combo_options as _combo_options,
    is_link as _is_link,
    link_source_id as _link_source_id,
    looks_like_model_files as _looks_like_model_files,
    sampler_chain,
    sampler_text_nodes,
)
from localm.pathsafe import confined_under, is_unc_or_device_path
from localm.pathscrub import OwnerFields, OwnerText, scoped_path_scrubber


# ---------------------------------------------------------------------------
#  Role-based node resolution (resolve nodes by class_type + graph edges)
# ---------------------------------------------------------------------------
#
#  A ComfyUI workflow is a dict of {node_id: {"class_type": str, "inputs": {...}}}.
#  An input value is either a literal or a LINK [source_node_id, output_index].
#  Hardcoding node ids (workflow["8"]["inputs"]["seed"]) breaks the moment a user
#  exports their own graph from ComfyUI, because the ids are arbitrary. Resolving
#  by ROLE - find the sampler by class_type, then follow its positive / negative /
#  latent edges to their source nodes - works on any graph that wires those roles,
#  so a local override does not have to preserve the template's exact ids.



def find_node_by_class(workflow: dict, *class_types: str):
    """First ``(id, node)`` whose class_type is one of *class_types*, else
    ``(None, None)``. Dict insertion order is preserved, so the first matching node
    in the graph wins."""
    for nid, node in workflow.items():
        if isinstance(node, dict) and node.get("class_type") in class_types:
            return str(nid), node
    return None, None


def find_nodes_by_class(workflow: dict, *class_types: str) -> list:
    """All ``(id, node)`` pairs whose class_type is one of *class_types*."""
    return [(str(nid), node) for nid, node in workflow.items()
            if isinstance(node, dict) and node.get("class_type") in class_types]


def resolve_sampler_roles(workflow: dict, info: Optional[dict] = None) -> dict:
    """Resolve ``{sampler, positive, negative, latent}`` to ``(node_id, node)``.

    ``sampler`` is the head of :func:`sampler_chain` (the first stage, whatever
    the dict order). ``positive`` / ``negative`` are the first text-holding node
    on that sampler's branch, traced back through conditioning nodes and its
    guider (:func:`sampler_text_nodes`); when no text node is reached, the
    sampler's direct source, unless that node is on the positive branch. ``latent``
    is the head sampler's ``latent_image`` source. A role is ``(None, None)``
    when it cannot be resolved."""
    roles: dict[str, tuple] = {"sampler": (None, None), "positive": (None, None),
                               "negative": (None, None), "latent": (None, None)}
    chain = sampler_chain(workflow, info)
    if not chain:
        return roles
    sid = chain[0]
    sampler = workflow[sid]
    roles["sampler"] = (sid, sampler)
    pos, neg = sampler_text_nodes(workflow, sid, info)
    for role, found in (("positive", pos), ("negative", neg)):
        nid = found[0] if found else _link_source_id(sampler, role)
        if nid is not None and nid in workflow and not (role == "negative" and nid in pos):
            roles[role] = (nid, workflow[nid])
    src = _link_source_id(sampler, "latent_image")
    if src is not None and src in workflow:
        roles["latent"] = (src, workflow[src])
    return roles


def set_seed_on(node: dict, seed: int) -> None:
    """Set whichever seed field a sampler node actually has (KSampler uses ``seed``;
    a RandomNoise / KSamplerAdvanced uses ``noise_seed``). Never invents a field the
    node does not declare, which ComfyUI would reject."""
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        return
    if "seed" in inputs:
        inputs["seed"] = seed
    elif "noise_seed" in inputs:
        inputs["noise_seed"] = seed


def set_seed_on_all(workflow: dict, seed: int) -> int:
    """Set the seed on EVERY sampler/noise node in the graph and return how many were
    set. A multi-sampler graph (a two-stage Wan high/low-noise split, an SDXL refiner)
    must get the seed on each stage, or a later stage stays on the template's fixed
    seed - making "random" output partially deterministic. Only touches nodes that
    actually declare a seed field (set_seed_on is a no-op otherwise)."""
    n = 0
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") in _SAMPLER_CLASSES or \
                node.get("class_type") == "RandomNoise":
            inputs = node.get("inputs")
            if isinstance(inputs, dict) and ("seed" in inputs or "noise_seed" in inputs):
                set_seed_on(node, seed)
                n += 1
    return n


def next_node_id(workflow: dict) -> str:
    """A node id not already used by *workflow* (max numeric id + 1, else a stable
    name). Injected helper nodes (e.g. a LoadImage for img2img/img2video) use this
    instead of a hardcoded id, which could clobber a node in a user's own graph."""
    numeric = [int(k) for k in workflow if str(k).isdigit()]
    if numeric:
        return str(max(numeric) + 1)
    base, i = "localm_node_", 0
    while f"{base}{i}" in workflow:
        i += 1
    return f"{base}{i}"


# ---------------------------------------------------------------------------
#  Per-component GPU placement: inject core Select*Device nodes by class
# ---------------------------------------------------------------------------
#
#  On a box ComfyUI sees as 2+ GPUs, ComfyUI core's SelectModelDevice /
#  SelectCLIPDevice / SelectVAEDevice nodes rehome a component onto another card
#  (deepclone_multigpu -> the loader's cached_patcher_init factory -> independent
#  weights on the target). We inject them so the second card carries real work.
#
#  Located BY CLASS, never by id: the existing template transforms hardcode ids
#  ("6","31",...) and KeyError on a user's arbitrary exported graph. A loader may
#  emit several components (CheckpointLoaderSimple: model=slot0, clip=slot1,
#  vae=slot2); a dedicated loader emits its one component at slot 0.

# Component -> ordered (loader class_type, output slot) candidates.
_COMPONENT_LOADERS = {
    "model": (("CheckpointLoaderSimple", 0), ("UNETLoader", 0),
              ("UnetLoaderGGUF", 0), ("UnetLoaderGGUFAdvanced", 0)),
    "clip": (("CheckpointLoaderSimple", 1), ("CLIPLoader", 0), ("DualCLIPLoader", 0),
             ("DualCLIPLoaderGGUF", 0), ("CLIPLoaderGGUF", 0)),
    "vae": (("CheckpointLoaderSimple", 2), ("VAELoader", 0)),
}

# Component -> the core placement node and the input name that carries the component.
_SELECT_NODE = {"model": "SelectModelDevice", "clip": "SelectCLIPDevice",
                "vae": "SelectVAEDevice"}

# Loaders that do NOT register ComfyUI's ``cached_patcher_init`` factory (ComfyUI-GGUF
# calls ``load_diffusion_model_state_dict`` / ``load_text_encoder_state_dicts`` directly,
# bypassing the path-based wrappers that set it - custom_nodes/ComfyUI-GGUF, pin 6ea2651).
# Cross-device placement of such a component needs that factory (``deepclone_multigpu``
# re-invokes it), so moving one would trip a ComfyUI RuntimeError that degrades back to a
# single card. A GGUF-loaded component is therefore SKIPPED with a SPECIFIC reason rather
# than emitted as a node ComfyUI cannot honor: only CORE-loaded components are relocated.
# The shipped image workflow's UNet is GGUF, but the size-free plan keeps the model on
# its card (never moved), so this only ever fires for a user's CUSTOM GGUF CLIP/VAE graph.
_GGUF_LOADERS = frozenset({
    "UnetLoaderGGUF", "UnetLoaderGGUFAdvanced", "DualCLIPLoaderGGUF", "CLIPLoaderGGUF",
})


def find_component_producers(workflow: dict, component: str) -> list:
    """Every ``(node_id, output_slot)`` producing *component*'s output, located BY
    CLASS, in ``_COMPONENT_LOADERS`` order and then graph order."""
    return [(nid, slot)
            for class_type, slot in _COMPONENT_LOADERS.get(component, ())
            for nid, _node in find_nodes_by_class(workflow, class_type)]


def find_component_producer(workflow: dict, component: str):
    """The first of :func:`find_component_producers`, or ``None`` when no such
    loader is present."""
    producers = find_component_producers(workflow, component)
    return producers[0] if producers else None


def _is_consumed(workflow: dict, producer_id, slot: int) -> bool:
    """Whether any input of *workflow* is wired to ``[producer_id, slot]``."""
    return any(_is_link(val) and str(val[0]) == str(producer_id) and val[1] == slot
               for node in workflow.values() if isinstance(node, dict)
               for val in node.get("inputs", {}).values())


def _reroute_output(workflow: dict, producer_id, slot: int, new_producer_id: str) -> None:
    """Repoint every input wired to ``[producer_id, slot]`` onto ``[new_producer_id, 0]``.

    Called BEFORE the new node is inserted, so the new node's own input (which will read
    from the loader) is never itself rewired. Id comparison is str-tolerant because a
    link source id may be int or str across hand-written vs exported graphs."""
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        for name, val in node.get("inputs", {}).items():
            if _is_link(val) and str(val[0]) == str(producer_id) and val[1] == slot:
                node["inputs"][name] = [new_producer_id, 0]


def inject_device_placement(workflow: dict, plan: Optional[dict]) -> list:
    """Inject the core ``Select*Device`` nodes to place each component named in *plan* on
    its target ``gpu:N``, rewiring each loader's consumers through its new node. Every
    loader of a component whose output is wired somewhere gets one.

    *plan* is ``{"model": "gpu:N"|None, "clip": ..., "vae": ...}``
    (:func:`localm.discover.plan_media_placement`); a ``None``/empty target keeps that
    component on its loader default (no injection). Returns human-readable notes: a
    component that could NOT be placed (no matching loader in this graph) is surfaced in
    the notes, never silently dropped. The caller pushes these to the user so a
    requested-but-skipped placement is visible."""
    notes = []
    for component, target in (plan or {}).items():
        if not target:
            continue
        select_class = _SELECT_NODE.get(component)
        if select_class is None:
            continue
        producers = find_component_producers(workflow, component)
        if not producers:
            notes.append(f"could not place {component} on {target}: no {component} loader "
                         "in this workflow (left on the default card)")
            continue
        used = [p for p in producers if _is_consumed(workflow, *p)] or producers[:1]
        placed = False
        gguf_classes: list = []
        for pid, slot in used:
            producer_class = workflow.get(pid, {}).get("class_type", "")
            if producer_class in _GGUF_LOADERS:
                # A GGUF loader has no cross-device factory (see _GGUF_LOADERS): moving it
                # would trip a ComfyUI RuntimeError and degrade back to one card.
                if producer_class not in gguf_classes:
                    gguf_classes.append(producer_class)
                continue
            new_id = next_node_id(workflow)  # reserved; not yet in workflow, so reroute skips it
            _reroute_output(workflow, pid, slot, new_id)
            workflow[new_id] = {
                "class_type": select_class,
                "inputs": {component: [pid, slot], "device": target},
            }
            placed = True
        if placed:
            notes.append(f"placing {component} on {target}")
        if gguf_classes:
            notes.append(f"could not place {component} on {target}: this workflow's "
                         f"{component} uses a GGUF loader ({', '.join(gguf_classes)}), which "
                         "cannot yet be moved across cards (a pending follow-up); left on "
                         "the default card")
    return notes


def resolve_media_placement(config: Optional[dict], api_url: str):
    """Decide per-component GPU placement for one media job: ``(plan, notice)``.

    The single DRY entry point the image/music/video plugins share (their VRAM/placement
    preamble is otherwise byte-identical). ``plan`` is passed to ``generate_*`` to inject
    the ``Select*Device`` nodes; ``notice`` is the user-facing line the plugin pushes.

    Three outcomes, and a requested capability that is not delivered is stated rather
    than silently dropped:

    - **Placement disabled** (the experimental ``comfy_gpu_placement`` toggle is off -
      the default - or no 2+ card split is configured): returns ``(None, <legacy
      notice>)`` - the single-card notice on a configured split and nothing on a plain
      box.
    - **Enabled and the running ComfyUI can place** (probe finds the Select*Device nodes
      and 2+ GPUs): returns ``(plan, <placement notice>)`` - the second card carries the
      text encoder + VAE.
    - **Enabled but the running ComfyUI cannot** (an old ComfyUI of the USER'S OWN,
      predating the nodes - or only one GPU visible): returns ``(None, <honest
      reason notice>)`` so the user learns WHY placement did not happen.

    Best-effort and never raises: the probe swallows its own errors and any doubt yields
    no plan (single-card floor). ``api_url`` must point at a ComfyUI already confirmed
    alive (call after ``ensure_available`` / ``ensure_comfy``) so ``/object_info`` reflects
    the running device set."""
    from localm.vram import media_split_notice
    cfg = config or {}
    # Gate 1 - the experimental toggle (default off).
    # Off -> single-card floor, legacy notice.
    if not cfg.get("comfy_gpu_placement"):
        return None, media_split_notice(cfg)
    # Gate 2 - only when a 2+ card split is actually applied. A cheap pre-check before
    # the /object_info probe that ties placement to a multi-GPU setup. Uses
    # applied_split_device_count (the loader-truth count that mirrors apply_gpu_split's
    # own gate), NOT split_device_count: the latter filters against a list_gpus() that
    # is structurally blind to Vulkan-only devices, so on the vulkan build a live 2-way
    # split collapses to <2 and would wrongly decline placement.
    # applied_split_device_count is Vulkan-sound. The probe in Gate 3 is the
    # authoritative "how many cards does ComfyUI see" check either way.
    from localm.discover import applied_split_device_count, plan_media_placement
    if applied_split_device_count(cfg) < 2:
        return None, media_split_notice(cfg)
    # Gate 3 - the running ComfyUI must offer the Select*Device nodes and enumerate
    # 2+ GPUs (probe /object_info). A ComfyUI without the nodes, or with one visible
    # card, declines with a stated reason, never a graph ComfyUI would reject.
    cap = probe_placement_capability(api_url)
    plan = plan_media_placement(cfg, gpu_options=cap.gpu_options) if cap.available else None
    return plan, media_split_notice(cfg, placement=plan, capability=cap,
                                    names=shown_card_names(api_url) if plan else ())


# ---------------------------------------------------------------------------
#  Pre-submit model validation (/object_info) - fail BEFORE the LLM unload
# ---------------------------------------------------------------------------
#
#  Before unloading the chat model (an expensive VRAM handoff) we ask ComfyUI which
#  model files each loader can actually see (GET /object_info) and confirm the
#  workflow's filenames exist. A missing file is named EXACTLY, and where the user
#  has the same model in a different precision/quant we auto-substitute the single
#  unambiguous variant. This turns a late "rejected (HTTP 400) after the unload"
#  into an early, specific error pointing at the Workflow panel.
#
#  Best-effort: when /object_info cannot be read it does NOT block - the submit-time
#  validation still applies. A best-effort early check is never escalated into a hard
#  failure that breaks an otherwise-working setup.

# Extensions that mark a combo's options as model files (so a value not in the list
# is a missing-model error we can name/fix), as opposed to an enum like sampler_name.
def comfy_object_info(api_url: str, timeout: float = 10.0) -> Optional[dict]:
    """ComfyUI's full ``/object_info`` map ``{class_type: spec}``, or None when it
    cannot be fetched or parsed (so the caller treats preflight as best-effort)."""
    try:
        with _comfy_urlopen(_comfy_route(api_url, "/object_info"), timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@dataclass(frozen=True)
class PlacementCapability:
    """Whether the RUNNING ComfyUI can do per-component GPU placement, and onto which
    positions. ``gpu_options`` are the live ``gpu:N`` strings the ``SelectModelDevice``
    device combo offers (ComfyUI's OWN index space); ``reason`` is set (and human-
    readable) whenever ``available`` is False, so a decline is never a silent mystery."""
    available: bool
    gpu_options: list
    reason: str = ""


# The three core placement nodes. All three must be present for a complete plan; the
# device combo is read from the model node (all three carry the same options set).
_PLACEMENT_NODES = ("SelectModelDevice", "SelectCLIPDevice", "SelectVAEDevice")


def probe_placement_capability(api_url: str, *,
                               timeout: float = 10.0) -> PlacementCapability:
    """Ask the LIVE ComfyUI (``/object_info``) whether it offers per-component placement
    and how many GPUs it enumerates. It decides two things:

    - It is the guard for a ComfyUI that PREDATES the multigpu nodes (first added
      upstream 2026-05-25, tag v0.23.0). There the probe returns unavailable and
      placement declines cleanly, rather than injecting a node ComfyUI would reject.
      That is only ever a ComfyUI of the user's OWN: localm's managed pin
      (``COMFYUI_PINNED_VERSION``) DOES offer the nodes (see
      ``COMFYUI_PLACEMENT_MIN_VERSION`` next to the pin itself).
    - It reads ComfyUI's OWN device enumeration (the ``gpu:N`` combo), which is
      authoritative about how many cards ComfyUI actually sees. (The caller's Gate 2
      uses ``applied_split_device_count`` as a cheap Vulkan-sound pre-filter; this probe
      is the authoritative device count either way.)

    Unavailable (with a named reason) when: ``/object_info`` cannot be read; any of the
    three ``Select*Device`` nodes is missing (old ComfyUI); or the device combo offers
    fewer than two ``gpu:N`` options (ComfyUI sees one card - nothing to place onto).
    Best-effort: on any doubt it returns unavailable, and the caller falls back to the
    single-card floor."""
    info = comfy_object_info(api_url, timeout=timeout)
    if not isinstance(info, dict):
        return PlacementCapability(False, [], "could not read ComfyUI /object_info")
    missing = [n for n in _PLACEMENT_NODES if n not in info]
    if missing:
        return PlacementCapability(
            False, [],
            "this ComfyUI does not offer per-component GPU placement (needs a ComfyUI "
            "with the multigpu nodes, upstream 2026-05-25 or newer)")
    options = _combo_options(info["SelectModelDevice"], "device") or []
    gpu_options = [o for o in options if isinstance(o, str) and o.startswith("gpu:")]
    if len(gpu_options) < 2:
        return PlacementCapability(
            False, gpu_options,
            "ComfyUI sees fewer than two GPUs, so there is no second card to place onto")
    return PlacementCapability(True, gpu_options)


def model_type_for_node(class_type: str) -> str:
    """The localm ``MODEL_TYPES`` value a ComfyUI loader node's model-file input
    holds, or ``"unknown"`` when the node name carries no usable signal.

    ONE derivation, shared by every caller: the ComfyUI-folder scanner
    (``model_manager/scan.py``, which reconciles its folder walk against
    ``/object_info``) and the media plugins' model-role wiring both key off this.

    Node-NAME based on purpose, not the input name: ComfyUI's ecosystem renames
    inputs freely across custom nodes (``unet_name`` / ``model_name`` /
    ``ckpt_name``) while the class name keeps the loader's role legible
    (``UNETLoader``, ``UnetLoaderGGUFAdvanced``, ``DualCLIPLoader``,
    ``VAELoader``, ``LoraLoader``). Order matters: a checkpoint loader is checked
    LAST of the positive cases so a name carrying both signals resolves to the
    more specific one.

    ``checkpoint`` maps to ``diffusion-unet``, matching
    ``scan.SUBFOLDER_MAPPING["checkpoints"]``: an all-in-one checkpoint bundles
    UNet + text encoder + VAE, and the registry files it under the UNet type from
    its folder. The scanner's ``/object_info`` pass only ever overwrites with a
    KNOWN type, and the music plugin - whose shipped ACE workflow's only model
    slot is a ``CheckpointLoaderSimple`` - matches its own declared
    ``music-unet`` role through this mapping.

    A node this cannot classify returns ``"unknown"`` rather than a guess: that
    is a real answer ("we could not tell"), and callers must not collapse it into
    "there is nothing here"."""
    name = (class_type or "").lower()
    if "unet" in name or "diffusion" in name:
        return "diffusion-unet"
    if "clip" in name or "textencode" in name:
        return "text-encoder"
    if "vae" in name:
        return "vae"
    if "lora" in name:
        return "lora"
    if "controlnet" in name:
        return "controlnet"
    if "checkpoint" in name or "ckpt" in name:
        return "diffusion-unet"
    return "unknown"


def _normalize_model_base(name: str) -> str:
    """A precision/quant-insensitive key for a model filename, so e.g.
    ``wan_5B_fp16.safetensors`` and ``wan_5B_fp8_scaled.safetensors`` share a base
    and one can stand in for the other. Drops the extension and ONLY unambiguous
    precision / quant markers (fp16/fp8/bf16/e4m3fn/scaled/qN...), keeping everything
    else.

    Crucially it does NOT drop bare digits or lone single letters: those are version
    / variant discriminators (``wan2.1`` vs ``wan2.2``, ``model_s`` vs ``model_m``,
    ``vae_1`` vs ``vae_2``) and collapsing them would merge genuinely different models
    into one base and trigger a WRONG auto-substitution - the opposite of "a single
    unambiguous precision variant"."""
    import re as _re
    n = name.lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    for ext in _MODEL_FILE_EXTS:
        if n.endswith(ext):
            n = n[: -len(ext)]
            break
    drop = _re.compile(
        r"^(fp8|fp16|fp32|f8|f16|f32|bf16|e\dm\d[a-z0-9]*|scaled|default|q\d+)$")
    kept = [t for t in _re.split(r"[^a-z0-9]+", n) if t and not drop.match(t)]
    return "".join(kept)


def _pick_variant(missing_name: str, options: list) -> Optional[str]:
    """The single unambiguous precision/quant variant of *missing_name* among
    *options*, or None when there are zero or more than one candidates (we never
    guess between several)."""
    base = _normalize_model_base(missing_name)
    if not base:
        return None
    cands = [o for o in options
             if o != missing_name and _normalize_model_base(o) == base]
    return cands[0] if len(cands) == 1 else None


@dataclass(frozen=True)
class MissingModelSlot:
    """One workflow input whose model file ComfyUI's /object_info reports as not
    installed, and no unambiguous precision/quant variant was found to sub in."""
    class_type: str
    input_name: str
    filename: str
    available_options: list


class ComfyModelsMissing(str):
    """The text about the model files ComfyUI does not have; ``files`` are their names."""

    files: list

    def __new__(cls, text: str, files: Optional[list] = None):
        said = super().__new__(cls, text)
        said.files = files or []
        return said


def push_missing_models(job, kind: str, said: str, **ask) -> None:
    """Push the ``MISSING_MODEL_EVENT`` of a ``ComfyModelsMissing`` *said* onto *job* ahead of its
    text line. *ask* is what the page repeats its check for missing *kind* models with. Does
    nothing for any other text."""
    if isinstance(said, ComfyModelsMissing):
        from localm.media.native_offer import MISSING_MODEL_EVENT
        job.push({"type": MISSING_MODEL_EVENT, "comfy": kind, "files": said.files, "text": str(said),
                  "ask": {k: v for k, v in ask.items() if v}})


def _format_missing(missing: list) -> ComfyModelsMissing:
    lines = ["ComfyUI is missing model files this workflow needs:"]
    for cls, field, name, options in missing:
        shown = ", ".join(options[:8]) + (", ..." if len(options) > 8 else "")
        avail = f" Available {field}: {shown}." if options else ""
        lines.append(
            f"  - '{name}' (the {field} for the {cls} node) is not installed.{avail}")
    # The message says nothing about whether the chat model was unloaded: this
    # function cannot tell from *missing* alone whether its own caller
    # (generate_image()/generate_music()/generate_video()) would have done the
    # unload, or the GUI plugins (image/music/video plug.py) already did it
    # earlier. The actual VRAM state is reported by the caller's own
    # reload-on-every-exit-path step.
    lines.append(
        "Install the file(s) into ComfyUI's models folder, or pick a workflow whose "
        "models you have on the Workflow panel of the Images, Music or Video page, then "
        "run again.")
    return ComfyModelsMissing("\n".join(lines), [name for _cls, _field, name, _options in missing])


def workflow_model_slots(workflow: dict, api_url: str, *,
                         info: Optional[dict] = None) -> Optional[list]:
    """Every model-file combo slot in *workflow*, resolved against ComfyUI's live
    ``/object_info``: ``[{"node_id", "class_type", "input_name", "current",
    "options"}, ...]``. This is the node/input walk ``preflight_models()`` uses to
    validate a workflow's model choices, exposed here for a model-picker UI too -
    one shared walk, not two independently-maintained ones.

    None when ``/object_info`` cannot be fetched (ComfyUI unreachable) - distinct
    from ``[]`` (reachable, but this workflow genuinely has no model-file inputs),
    so a caller can tell "cannot determine" from "determined: none"."""
    if not info:
        info = comfy_object_info(api_url)
    if not info:
        return None
    slots = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        spec = info.get(node.get("class_type"))
        inputs = node.get("inputs")
        if not isinstance(spec, dict) or not isinstance(inputs, dict):
            continue
        for input_name, value in inputs.items():
            if not isinstance(value, str):
                continue
            options = _combo_options(spec, input_name)
            if options is None or not _looks_like_model_files(options, current=value):
                continue
            slots.append({
                "node_id": str(node_id),
                "class_type": node.get("class_type"),
                "input_name": input_name,
                "current": value,
                "options": options,
            })
    return slots


def apply_model_overrides(workflow: dict, overrides: dict) -> int:
    """Apply per-node model-slot overrides to *workflow* in place.

    *overrides* is ``{node_id: {input_name: value}}`` (the shape a client builds
    from ``workflow_model_slots()``'s ``node_id``/``input_name``). Only writes a
    field that ALREADY exists as a plain string input on that node - never creates
    a new key, never touches a link/number input - so a malformed or stale
    override can at worst no-op, never corrupt the graph. Returns how many fields
    were actually changed."""
    changed = 0
    if not isinstance(overrides, dict):
        return 0
    for node_id, fields in overrides.items():
        node = workflow.get(str(node_id))
        if not isinstance(node, dict) or not isinstance(fields, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for input_name, value in fields.items():
            if (input_name in inputs and isinstance(inputs[input_name], str)
                    and isinstance(value, str) and inputs[input_name] != value):
                inputs[input_name] = value
                changed += 1
    return changed


def preflight_models(workflow: dict, api_url: str, *, on_progress=None,
                     info: Optional[dict] = None) -> tuple[bool, str]:
    """Validate every loader's model file against ComfyUI ``/object_info`` BEFORE the
    caller unloads the chat model.

    Mutates *workflow* in place to substitute the single unambiguous precision/quant
    variant for a missing file. Returns ``(ok, message)``: ``ok=False`` with a
    specific, Workflow-panel-pointing error when a required model is missing and no
    one variant fits; ``ok=True`` (empty message) otherwise. Best-effort: returns
    ``(True, "")`` when /object_info is unavailable (defer to submit-time validation)."""
    slots = workflow_model_slots(workflow, api_url, info=info)
    if slots is None:
        return True, ""        # cannot validate -> defer to submit-time validation
    missing: list = []
    subs: list = []
    for slot in slots:
        value, options = slot["current"], slot["options"]
        if value in options:
            continue            # the file is present - good
        variant = _pick_variant(value, options)
        if variant is not None:
            workflow[slot["node_id"]]["inputs"][slot["input_name"]] = variant
            subs.append((slot["class_type"], slot["input_name"], value, variant))
        else:
            missing.append((slot["class_type"], slot["input_name"], value, options))
    if on_progress:
        for cls, _field, old, new in subs:
            try:
                on_progress(
                    f"Model '{old}' is not installed; substituting '{new}' "
                    f"(same model, different precision) for the {cls} node.")
            except Exception:
                pass
    if missing:
        return False, _format_missing(missing)
    return True, ""


def describe_missing_models(workflow: dict, api_url: str) -> list:
    """Read-only variant of the ``preflight_models`` check: reports missing model
    slots as ``MissingModelSlot`` entries WITHOUT applying substitutions or
    otherwise mutating *workflow*. Used by a pre-check (e.g. before a user
    clicks Generate) that must not have side effects on the caller's workflow
    dict. Built on the same ``workflow_model_slots()`` walk ``preflight_models``
    uses - one shared walk, not a third independently-maintained one. Returns
    ``[]`` when /object_info is unavailable (same best-effort behavior as
    ``preflight_models``) or nothing is missing."""
    slots = workflow_model_slots(workflow, api_url)
    if slots is None:
        return []
    return [MissingModelSlot(slot["class_type"], slot["input_name"],
                             slot["current"], slot["options"])
            for slot in slots if not slot_is_satisfied(slot)]


def slot_is_satisfied(slot: dict) -> bool:
    """True when ComfyUI can actually serve the model file a *slot* asks for:
    either the exact filename is among the live options, or a single unambiguous
    precision/quant variant of it is (which ``preflight_models`` substitutes in).

    Split out of ``describe_missing_models`` so the model-picker/role surfaces
    report "installed" by the SAME rule preflight uses to decide "missing".

    A non-string ``current`` is unsatisfied rather than an exception. It cannot
    arise from ``workflow_model_slots`` (which only emits string-valued inputs);
    it keeps a hand-built slot dict from raising deep inside the filename
    normaliser."""
    value = slot.get("current")
    options = slot.get("options") or []
    if not isinstance(value, str):
        return False
    if value in options:
        return True             # the file is present - good
    # an unambiguous substitute exists - not "missing"
    return _pick_variant(value, options) is not None


# ---------------------------------------------------------------------------
#  VRAM management
# ---------------------------------------------------------------------------

def localm_v1_base(url: Optional[str]) -> Optional[str]:
    """*url* as a ``/v1`` base: a server root (what ``LOCALM_URL`` holds) gets
    ``/v1`` appended, an address already ending in ``/v1`` is kept. None and
    empty stay None."""
    from localm.localm_url import v1_base
    return v1_base(url)


def unload_failed_notice(reason: str, label: str = "media") -> str:
    """The one-line notice for a chat-model unload that did not happen."""
    hint = (" Set LOCALM_API_KEY to that server's key."
            if reason in ("HTTP 401", "HTTP 403") else "")
    return (f"Could not unload the chat model ({reason}) - the {label} model may "
            f"run low on VRAM.{hint}")


def _localm_unload(localm_url: Optional[str] = None,
                    instance_token: Optional[str] = None, *,
                    media: bool = True,
                    on_failure: Optional[Callable[[str], None]] = None,
                    label: str = "media") -> Optional[dict]:
    """
    Ask a localm server to release its model from GPU memory. With *media*
    False the server's own idle native media runtimes stay loaded
    (``?media=false``); a native media job passes that so it keeps the worker
    it is about to use.

    Reads LOCALM_URL from the environment if *localm_url* is not given, and
    authenticates via ``auth.resolve_bearer_headers`` (the owner key - env,
    else the persisted ``auth.key`` - or, in open/keyless mode, *instance_token*).
    The ``/v1/models/unload`` endpoint requires the models-write scope, so an
    UNAUTHENTICATED POST is rejected with 401 and the chat model stays resident
    in VRAM - the media model then loads on top of it, exceeds total VRAM and
    hangs the GPU driver. For the same reason the
    built-in TLS cert of a loopback ``https`` self-call must be trusted, exactly
    as the media-job model reload does (``localm.tls.requests_verify``); plain
    ``urllib`` would reject the self-signed cert and silently skip the unload.

    *on_failure*: when the URL is set and the unload did not happen, called
    once with ``unload_failed_notice(reason, label)``, where *reason* names the
    HTTP status (``HTTP 403``), a refused redirect, or the connection error.

    *instance_token*: when None, the attach token of this home's registry
    entry at exactly that address is used (``localm_url.registry_token``).
    Otherwise this is a FALLBACK path, reached only when the primary,
    already-authenticated ``vram.unload_chat_for_media`` call (which threads
    the same instance token) reported failure. A genuinely open (keyless)
    server still needs a credential here for the same reason it needs one on
    the primary path - see ``selfclient.self_request``'s docstring.

    Silent no-op when the URL is unset. Returns the server's JSON result
    (``status``, plus ``vram_freed`` / ``vram_before_bytes`` /
    ``vram_after_bytes`` when VRAM is measurable at all) on success, or None on
    any failure - never blocks generation if localm is not in the picture.

    Do not read the VRAM numbers without checking ``vram_reading_uncertain``:
    when set, the GPU probe behind them timed out or was busy, so they may be a
    stale cached reading and ``vram_freed`` may be null (unverifiable) rather
    than a real True/False - see http_server._add_vram_fields. A box with no VRAM
    telemetry at all simply omits the three fields.
    """
    url = localm_v1_base(localm_url or os.environ.get("LOCALM_URL", ""))
    if not url:
        return None

    def _failed(reason: str) -> None:
        if on_failure is not None:
            on_failure(unload_failed_notice(reason, label))

    try:
        from localm import tls as _tls
        from localm.auth import resolve_bearer_headers
        from localm.loopback_http import local_request
        if instance_token is None:
            from localm.localm_url import registry_token
            instance_token = registry_token(url)
        headers = resolve_bearer_headers(instance_token)
        # Unload waits for any in-flight generation to finish AND for VRAM to be
        # actually reclaimed before it returns (it must not free the context
        # mid-decode), so give it time. A redirect is returned, not followed,
        # and counts as a failed unload.
        target = f"{url}/models/unload" + ("" if media else "?media=false")
        resp = local_request("POST", target, headers=headers, timeout=180,
                             verify=_tls.requests_verify(url))
        if 300 <= resp.status_code < 400:
            _failed(f"redirect HTTP {resp.status_code} refused")
            return None
        if not resp.ok:
            _failed(f"HTTP {resp.status_code}")
            return None
        try:
            return resp.json()
        except Exception:
            return {"status": "unloaded"}
    except Exception as e:
        _failed(f"{type(e).__name__}: {e}")
        return None


class ComfyRedirectRefused(Exception):
    """A ComfyUI HTTP call tried to redirect and localm refused it. See
    _RefuseRedirect."""


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """sanitize_comfy_url (below) screens only the CONFIGURED comfy_api_url, at
    resolution time. A redirect target is chosen by the remote ComfyUI AFTER
    that check has already run, and urllib's default opener follows up to 10
    such redirects with no validation at all - so a hostile or compromised
    ComfyUI (which may be another machine, over plain http) could answer any
    request with a 3xx straight past the guard, e.g. to a cloud-metadata
    address. ComfyUI's HTTP API has no legitimate reason to redirect, so every
    hop is refused outright here rather than re-validated per hop."""

    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        raise ComfyRedirectRefused(
            f"ComfyUI tried to redirect (HTTP {code}, to {newurl!r}); refusing "
            "- the redirect target is not policy-checked")


def _comfy_urlopen(req_or_url, *, timeout=None):
    """Every ComfyUI HTTP call in this module goes through this, never a bare
    urllib.request.urlopen - see _RefuseRedirect."""
    return verified_urlopen(req_or_url, timeout=timeout, handlers=(_RefuseRedirect,))


_COMFY_LOOPBACK_DEFAULT = "http://127.0.0.1:8188"

# Addresses whose ComfyUI serves its routes only without the /api prefix, as
# _open_system_stats found out.
_unprefixed_urls: set[str] = set()


def _comfy_route(api_url: str, path: str) -> str:
    """The URL of ComfyUI's route *path* (``/prompt``) at *api_url*: under ``/api``,
    but not when *api_url* already ends with it or is in ``_unprefixed_urls``."""
    base = api_url.rstrip("/")
    prefix = "" if base.endswith("/api") or base in _unprefixed_urls else "/api"
    return f"{base}{prefix}{path}"


def _open_system_stats(api_url: str, timeout: float):
    """The open response of ``GET /system_stats`` at *api_url*, asked under ``/api``
    and, when that is a 404, without it. The form that answers is used for the later
    requests to *api_url*. Raises what ``_comfy_urlopen`` raises for the last form
    asked."""
    base = api_url.rstrip("/")
    if base.endswith("/api"):
        return _comfy_urlopen(f"{base}/system_stats", timeout=timeout)
    try:
        response = _comfy_urlopen(f"{base}/api/system_stats", timeout=timeout)
        _unprefixed_urls.discard(base)
        return response
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    response = _comfy_urlopen(f"{base}/system_stats", timeout=timeout)
    if base not in _unprefixed_urls:
        from localm.debuglog import logger
        logger.info("the ComfyUI at %s has no /api routes; using the ones without it", base)
        _unprefixed_urls.add(base)
    return response


def sanitize_comfy_url(url: str) -> str:
    """Return *url* unless its host is link-local / cloud-metadata (or the guard
    itself cannot validate it), in which case warn and fall back to the loopback
    default. Defense-in-depth so an ADMIN-set comfy_api_url cannot turn the comfy
    control calls (free / interrupt / stop) into an SSRF probe of cloud metadata.
    Loopback + LAN + public are allowed - a real ComfyUI runs on any of those."""
    sanitized, _warning = sanitize_comfy_url_checked(url)
    return sanitized


def sanitize_comfy_url_checked(url: str) -> tuple:
    """Same guard as ``sanitize_comfy_url``, also returning a user-facing warning
    string (or None when the URL passed unchanged). A caller with an actual
    warning channel (a media plugin's ``settings()``) uses this instead, so the
    guard replacing an admin-set URL reaches the user instead of only the debug
    log."""
    try:
        host = netpolicy.check_url_shape(url)
        if netpolicy.is_link_local_host(host):
            from localm.debuglog import logger
            logger.warning(
                "comfy_api_url %r targets a link-local/metadata address; ignoring "
                "it and using the loopback default", url)
            return _COMFY_LOOPBACK_DEFAULT, (
                f"The ComfyUI address {url!r} targets a link-local/metadata address; "
                f"ignoring it and using the loopback default instead")
    except Exception as e:
        # FAIL CLOSED: if the guard itself cannot parse or verify the URL (e.g.
        # urlparse raising "Invalid IPv6 URL"), it refuses - returning the URL
        # unchecked would silently approve exactly what this guard exists to
        # refuse. A URL the guard cannot parse is not a working ComfyUI
        # endpoint anyway.
        from localm.debuglog import logger
        logger.warning(
            "comfy_api_url %r could not be validated (%s); ignoring it and "
            "using the loopback default", url, e)
        return _COMFY_LOOPBACK_DEFAULT, (
            f"The ComfyUI address {url!r} could not be validated ({e}); ignoring it "
            f"and using the loopback default instead")
    return url, None


def configured_api_url(cfg: dict, plugin_url: Optional[str] = None) -> str:
    """The ComfyUI address the settings in *cfg* give, not yet screened
    (``sanitize_comfy_url``): *plugin_url* (a media plugin's ``comfy.api_url``),
    else ``comfy_api_url``. "" when neither is set, and while localm's own
    ComfyUI is active; ``default_api_url`` answers then."""
    from localm.media.managed_comfy import managed_comfy_active
    if managed_comfy_active(cfg):
        return ""
    return str(plugin_url or cfg.get("comfy_api_url") or "")


def default_api_url() -> str:
    """ComfyUI base URL when no media plugin's own address applies. While a
    localm-MANAGED instance is installed and selected: ``FLUX_API_URL``, else
    that instance. Otherwise the ``comfy_api_url`` config key, else
    ``FLUX_API_URL``, else the ComfyUI default port. A link-local /
    cloud-metadata target is refused and falls back to loopback.

    The managed-ComfyUI hook is the ONLY managed touch in this module and is
    confined to TARGET RESOLUTION (never the launch/spawn path): it returns None
    until a managed instance actually exists on disk."""
    env = os.environ.get("FLUX_API_URL")
    try:
        from localm.media.managed_comfy import managed_comfy_api_url_if_active
        managed = managed_comfy_api_url_if_active()
        if managed:
            return sanitize_comfy_url(env.rstrip("/")) if env else managed
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("managed-ComfyUI URL lookup failed; falling back to the configured "
                     "/ default ComfyUI URL: %s", e)
    configured = ""
    try:
        from localm.config import load_config
        configured = str(load_config().get("comfy_api_url") or "")
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("comfy_api_url cannot be read; using FLUX_API_URL or the default: %s", e)
    chosen = configured or env
    return sanitize_comfy_url(chosen.rstrip("/")) if chosen else _COMFY_LOOPBACK_DEFAULT


def free_comfy_vram(api_url: Optional[str] = None) -> bool:
    """
    Ask ComfyUI to unload its models and free VRAM (POST /free).

    Returns True when ComfyUI accepted the request. Used after generation
    so the chat model can be reloaded immediately instead of spilling into
    system RAM next to a resident FLUX. Both an HTTP error (older ComfyUI
    builds without /free) and a network error return False; each is logged at
    debug level so the two can be told apart, and callers then leave the LLM
    reload lazy.
    """
    url = (api_url or default_api_url()).rstrip("/")
    try:
        body = json.dumps({"unload_models": True, "free_memory": True}).encode()
        req = urllib.request.Request(
            _comfy_route(url, "/free"), data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with _comfy_urlopen(req, timeout=_FREE_TIMEOUT_S):
            return True
    except urllib.error.HTTPError as e:
        # Distinguish the documented older-build case (no /free endpoint) from a
        # real network failure below, so a missing endpoint is not mistaken for
        # ComfyUI being unreachable.
        from localm.debuglog import logger
        logger.debug("free_comfy_vram: ComfyUI /free returned HTTP %s (%s) at %s; "
                     "likely an older build without /free", e.code, e.reason, url)
        return False
    except (urllib.error.URLError, Exception) as e:
        # A real network/connection failure reaching ComfyUI, not a missing endpoint.
        from localm.debuglog import logger
        logger.debug("free_comfy_vram: could not reach ComfyUI /free at %s: %s", url, e)
        return False


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

# api_url -> the refused redirect its last /system_stats probe answered with.
_last_redirect: dict[str, str] = {}


def _comfy_alive(api_url: str, timeout: float = 3.0) -> bool:
    """Quick reachability probe so callers can fail fast with a clear error.
    A refused redirect is remembered for ``_redirect_detail``."""
    try:
        with _open_system_stats(api_url, timeout):
            _last_redirect.pop(api_url, None)
            return True
    except ComfyRedirectRefused as e:
        _last_redirect[api_url] = str(e)
        return False
    except Exception:
        _last_redirect.pop(api_url, None)
        return False


def _redirect_detail(api_url: str) -> Optional[str]:
    """``"it answers with a redirect, which localm refuses (...)"`` when the last
    ``_comfy_alive`` probe of *api_url* was refused a redirect, else None. Makes
    no request."""
    reason = _last_redirect.get(api_url)
    return f"it answers with a redirect, which localm refuses ({reason})" if reason else None


def comfy_failure_detail(api_url: str, timeout: float = 10.0) -> Optional[str]:
    """Why ``/system_stats`` at *api_url* does not answer as a healthy ComfyUI.

    Returns None when it answers normally, ``"it answers HTTP <code>"`` when it
    responds with an HTTP error (a ComfyUI whose GPU context broke answers 500),
    or ``"it does not answer"`` when nothing usable comes back within *timeout*.
    Never raises."""
    try:
        with _open_system_stats(api_url, timeout):
            return None
    except urllib.error.HTTPError as e:
        return f"it answers HTTP {e.code}"
    except ComfyRedirectRefused as e:
        return f"it answers with a redirect, which localm refuses ({e})"
    except Exception:
        return "it does not answer"


# api_url -> the device error a job on localm's own ComfyUI reported there. Set
# by comfy_poll_until_done, cleared when that process is stopped or replaced.
_device_errors: dict[str, str] = {}
_device_errors_lock = threading.Lock()

_DEVICE_ERROR_MARKERS = (
    "hip error", "cuda error", "hiperror", "cudaerror", "acceleratorerror",
    "device-side assert", "illegal memory access", "unspecified launch failure",
)


def is_comfy_device_error(detail) -> bool:
    """True when a ComfyUI execution-error *detail* is a GPU runtime fault that
    leaves the ComfyUI process unusable (a HIP/CUDA error, an AcceleratorError),
    and False for an out-of-memory error, which ComfyUI recovers from."""
    if not detail:
        return False
    text = str(detail).lower()
    if "out of memory" in text:
        return False
    return any(m in text for m in _DEVICE_ERROR_MARKERS)


def mark_comfy_device_error(api_url: str, detail: str) -> None:
    """Record that a job at *api_url* hit a GPU runtime fault, so the next
    ``ensure_comfy`` restarts localm's own ComfyUI there before using it."""
    first_line = str(detail).strip().splitlines()[0] if str(detail).strip() else ""
    with _device_errors_lock:
        _device_errors[api_url.rstrip("/")] = first_line[:200] or "a GPU error"


def comfy_device_error(api_url: str) -> Optional[str]:
    """The recorded GPU fault for *api_url* (see mark_comfy_device_error), or None."""
    with _device_errors_lock:
        return _device_errors.get(api_url.rstrip("/"))


def clear_comfy_device_error(api_url: str) -> None:
    with _device_errors_lock:
        _device_errors.pop(api_url.rstrip("/"), None)


# ---------------------------------------------------------------------------
#  Readiness cache - de-duplicate back-to-back reachability probes
#
#  A confirmation that ComfyUI answered is remembered per api_url and reused
#  instead of re-pinging: one media submission otherwise pings /system_stats
#  twice back-to-back (once at the route-handler layer via ensure_available,
#  once again at the top of the generator function).
#
#  It is remembered for a few SECONDS, not for the process lifetime: an OOM on
#  a large render, a ZLUDA/ROCm torch crash, the user closing its window, or
#  VRAM eviction all kill ComfyUI mid-session, and a permanent entry would
#  report a DEAD ComfyUI as running - every later generation would then submit
#  to a dead server and fail with an opaque ConnectionError, with both recovery
#  paths (auto-launch from comfy_workdir, and the actionable "not reachable"
#  message) disabled.
#
#  The TTL still collapses the double-ping inside one submission, which is
#  milliseconds apart. mark_comfy_dead() (from stop_comfy(), and internally when
#  ensure_comfy() can no longer reach it) clears the entry outright.
# ---------------------------------------------------------------------------

# How long a confirmed-reachable result stays trusted. Sized for the back-to-back
# double-ping this cache exists to collapse, NOT for "ComfyUI stays up".
_CONFIRM_TTL_SECONDS = 5.0

# api_url -> time.monotonic() when it was last confirmed reachable. monotonic, so
# a wall-clock change (NTP, DST) cannot make an entry look fresh or ancient.
_confirmed_alive: dict[str, float] = {}


def mark_comfy_alive(api_url: str) -> None:
    _confirmed_alive[api_url.rstrip("/")] = time.monotonic()


def mark_comfy_dead(api_url: str) -> None:
    _confirmed_alive.pop(api_url.rstrip("/"), None)


def is_comfy_confirmed(api_url: Optional[str] = None) -> bool:
    """True when *api_url* was confirmed reachable within the last
    ``_CONFIRM_TTL_SECONDS`` and nothing has invalidated it since.

    Time-bounded: a confirmation is evidence that ComfyUI was up a moment ago,
    never a promise that it still is (see the section comment above).
    """
    seen = _confirmed_alive.get((api_url or default_api_url()).rstrip("/"))
    return seen is not None and (time.monotonic() - seen) < _CONFIRM_TTL_SECONDS


def warm_comfy_status_async(api_url: Optional[str] = None) -> None:
    """Fire-and-forget readiness check for the "on app start" trigger: primes
    the cache without blocking plugin registration and without attempting to
    launch ComfyUI - only the on-demand triggers do that."""
    import threading

    url = (api_url or default_api_url()).rstrip("/")

    def _check() -> None:
        if _comfy_alive(url):
            mark_comfy_alive(url)

    threading.Thread(target=_check, name="comfy-status-warm", daemon=True).start()


def history_execution_error(entry: dict) -> Optional[str]:
    """Return a human-readable ComfyUI execution error from a ``/history`` entry,
    or None when the job did not error.

    When a node crashes mid-render (a missing model, an ACE-Step/ComfyUI version
    mismatch, an OOM) ComfyUI still records the prompt in ``/history`` but with
    ``status.status_str == "error"`` and an ``("execution_error", {...})`` message
    carrying the node type and exception text. The poll loops otherwise only look
    for an output artifact and, finding none, report a generic "no output"; this
    surfaces the actual reason instead."""
    status = entry.get("status") or {}
    for m in (status.get("messages") or []):
        if isinstance(m, (list, tuple)) and len(m) >= 2 and m[0] == "execution_error":
            info = m[1] if isinstance(m[1], dict) else {}
            node = info.get("node_type") or info.get("node_id")
            exc = (info.get("exception_message")
                   or info.get("exception_type") or "").strip()
            detail = " ".join(p for p in (exc, f"(node {node})" if node else "") if p)
            if detail:
                return detail
    if status.get("status_str") == "error":
        return "ComfyUI reported an execution error (no detail in /history)."
    return None


# ---------------------------------------------------------------------------
#  Reactive ComfyUI __func__ regression detection + offer
# ---------------------------------------------------------------------------
#
#  A ComfyUI CORE regression in comfy_api/internal/__init__.py's
#  make_locked_method_func does `getattr(type_obj, func).__func__`, assuming a
#  node's FUNCTION is a bound method. A node whose FUNCTION resolves to a plain
#  function (the core audio VAEDecodeAudio, used by native ACE-Step) has no
#  `.__func__` -> AttributeError. localm only submits a workflow + polls, so this
#  is purely upstream. ComfyUI is not assumed broken: only when a REAL generation
#  hits this exact error is a localm-side, in-memory shim offered (see comfy_shim/).

def is_known_comfy_func_regression(detail) -> bool:
    """True when a ComfyUI execution-error detail is the known upstream
    make_locked_method_func __func__ regression (Comfy-Org/ComfyUI #12116,
    patientx/ComfyUI-Zluda #424). ONLY this specific error triggers the reactive
    offer; every other execution error is unrelated and is left alone."""
    if not detail:
        return False
    text = str(detail)
    return ("has no attribute '__func__'" in text
            or "make_locked_method_func" in text)


def comfy_exec_error_message(payload, api_url: Optional[str] = None) -> str:
    """Build the message for a ComfyUI POLL_EXEC_ERROR. For an unrelated error this
    is the plain wording. For the known __func__
    regression it is a richer, actionable message: what it is, that the fix is
    localm-side and in-memory (writes NOTHING into the user's ComfyUI install and
    self-expires once ComfyUI is fixed), and how to apply it."""
    detail = "" if payload is None else str(payload)
    if not is_known_comfy_func_regression(detail):
        return f"ComfyUI execution failed: {detail}"
    localm_started = spawned_pid(api_url) is not None
    apply_hint = (
        "localm can restart the ComfyUI it launched and retry with the fix."
        if localm_started else
        "Close your ComfyUI first (localm never touches a ComfyUI it did not "
        "start), then let localm launch a fixed one (needs comfy_workdir set).")
    return (
        "ComfyUI execution failed: " + detail + "\n"
        "This is a known ComfyUI core regression (Comfy-Org/ComfyUI #12116, "
        "patientx/ComfyUI-Zluda #424): a node whose function is a plain function "
        "(the native ACE-Step audio decode) trips an internal __func__ access.\n"
        "localm can apply an in-memory, localm-side compatibility shim - it patches "
        "ONLY a ComfyUI that localm itself starts (via a PYTHONPATH env var), writes "
        "NOTHING into your ComfyUI install, and self-expires once ComfyUI ships its "
        "own fix. " + apply_hint + "\n"
        "To stop being asked, turn on 'Fix ComfyUI ACE-Step __func__ crash (in-memory)' "
        "in Settings > Media (or run: localm config comfy_func_shim on).")


# ---------------------------------------------------------------------------
#  Managed-ComfyUI re-offer: the __func__ regression re-offers managed ComfyUI ONCE
# ---------------------------------------------------------------------------
#
#  The shim (above) fixes THIS run in memory. As a durable answer, the __func__
#  crash ALSO offers localm's own managed, patched ComfyUI (`localm comfy setup`)
#  - the fix-for-good - but at most ONCE (a persisted flag), never when a managed
#  instance already exists (localm then already routes to the patched managed
#  one), and never for an unrelated error. This is a pure decision + message; the
#  CLI offer point (cli/media.py) presents it alongside the shim offer.

_MANAGED_SETUP_OFFERED_KEY = "comfy_managed_setup_offered"


def should_offer_managed_comfy_setup(detail, cfg: Optional[dict] = None) -> bool:
    """True when the ONE-TIME durable-fix offer (set up localm's own managed,
    patched ComfyUI) should be surfaced for a media error.

    Gated on all three: the error is the known upstream ``__func__`` regression,
    NO managed ComfyUI is installed yet (else the offer is moot - localm already
    routes to the patched managed instance), and
    localm has not already made this offer (the persisted
    ``comfy_managed_setup_offered`` flag). Any one false -> no offer, so it never
    nags. A managed-install check that itself errors fails SAFE toward not offering
    (never surface something the user may already have)."""
    if not is_known_comfy_func_regression(detail):
        return False
    try:
        from localm.media.managed_comfy import is_managed_comfy_installed
        if is_managed_comfy_installed():
            return False
    except Exception:
        return False
    if cfg is None:
        try:
            from localm.config import load_config
            cfg = load_config()
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("could not load config to check the managed-ComfyUI setup-offer "
                         "flag; the one-time offer may show again: %s", e)
            cfg = {}
    try:
        return not bool(cfg.get(_MANAGED_SETUP_OFFERED_KEY))
    except AttributeError:
        return False


def managed_comfy_setup_offer_message() -> str:
    """The one-time durable-fix offer text: set up localm's OWN managed, patched
    ComfyUI so the recurring upstream regression cannot recur. Points at the
    explicit opt-in command (`localm comfy setup`); the user's own ComfyUI is left
    untouched. Framed as the fix-for-good next to the shim's fix-this-run."""
    return (
        "This is a recurring upstream ComfyUI bug. For a durable fix - not just a "
        "patch for this run - localm can set up its OWN managed, patched ComfyUI so "
        "it cannot recur; your own ComfyUI is left untouched. To set it up:\n"
        "  localm comfy setup")


def mark_managed_comfy_setup_offered() -> None:
    """Persist ``comfy_managed_setup_offered=True`` so the durable-fix offer is made
    at most ONCE (it never nags). Written directly (like the shim's
    ``comfy_func_shim``), not through the settings form. Best-effort: a failure to
    persist must not break the media error path (worst case the offer reappears next
    time - annoying, not harmful), so it is logged at debug, never muted blind."""
    try:
        from localm.config import update_config
        update_config(lambda cfg: cfg.__setitem__(_MANAGED_SETUP_OFFERED_KEY, True))
    except Exception:
        from localm.debuglog import logger
        logger.debug("could not persist %s (the managed-ComfyUI offer may show "
                     "again next time)", _MANAGED_SETUP_OFFERED_KEY, exc_info=True)


def _derive_workdir_from_cmd(launch_cmd: str) -> Optional[str]:
    """The folder of the launcher script, so a .bat / .sh that references paths
    relative to its own location (the ComfyUI + ZLUDA convention, e.g. a copied
    ``launch-comfyui.bat`` next to ``python_embeded`` / ``venv``) runs from the
    right place even when ``comfy_workdir`` was not set. Best-effort: returns the
    parent of the first token that is an existing file, else None."""
    import shlex
    if os.name == "nt":
        tokens = [cmdline.first_word(cmdline.windows_line(launch_cmd))]
    else:
        try:
            tokens = shlex.split(launch_cmd)
        except ValueError:
            tokens = launch_cmd.split()
    for tok in tokens:
        tok = tok.strip().strip('"').strip("'")
        if not tok:
            continue
        try:
            p = Path(tok)
        except Exception:
            break
        if p.is_file():
            return str(p.parent)
        break  # only the first token is the program/script being launched
    return None


_LAUNCHER_READ_BYTES = 256 * 1024
_COMMENT_LINE = re.compile(r"\s*(#|::|@?rem\b)", re.I)


def _names_a_card(launch_cmd: str, workdir: Optional[str],
                  ways: tuple = ("--cuda-device", "--default-device", "CUDA_VISIBLE_DEVICES")) -> bool:
    """Whether the start command of a ComfyUI, or a script it starts (a path of its own or in
    *workdir*), names a card for it outside comment lines, in one of the *ways*."""
    import shlex

    from localm.debuglog import logger
    text = launch_cmd
    try:
        words = (cmdline.split_windows_rules(cmdline.windows_line(launch_cmd)) or [] if os.name == "nt"
                 else shlex.split(launch_cmd))
    except ValueError:
        words = launch_cmd.split()
    for word in words:
        if word.lower().endswith((".bat", ".cmd", ".sh")):
            try:
                with open(Path(workdir or ".") / word, "rb") as f:
                    script = f.read(_LAUNCHER_READ_BYTES).decode("utf-8", "replace")
                text += "\n".join(line for line in script.splitlines() if not _COMMENT_LINE.match(line))
            except OSError as e:
                logger.debug("the ComfyUI start script %s could not be read: %s", word, e)
    return any(name in text for name in ways)


# Common ComfyUI launcher scripts, in priority order. A user's own
# launch-comfyui.* (the convention from the ComfyUI + ZLUDA community) is
# preferred over the stock launcher, so localm uses the setup the user already
# has instead of imposing its own.
_LAUNCHER_NAMES_WIN = (
    "launch-comfyui.bat", "comfyui.bat", "run_nvidia_gpu.bat",
    "run_amd_gpu.bat", "run_cpu.bat", "run.bat",
)
_LAUNCHER_NAMES_POSIX = (
    "launch-comfyui.sh", "comfyui.sh", "run_nvidia_gpu.sh",
    "run_amd_gpu.sh", "run_cpu.sh", "run.sh",
)


def _venv_python(folder: Path) -> Optional[Path]:
    """A ComfyUI install's own venv interpreter, if present (venv/ or .venv/)."""
    if os.name == "nt":
        cands = [folder / "venv" / "Scripts" / "python.exe",
                 folder / ".venv" / "Scripts" / "python.exe"]
    else:
        cands = [folder / "venv" / "bin" / "python",
                 folder / ".venv" / "bin" / "python"]
    for c in cands:
        if c.is_file():
            return c
    return None


def discover_launch_cmd(folder: Path) -> Optional[str]:
    """Build a launch command for an existing ComfyUI install in *folder*.

    Prefers a launcher script the user already has (their own launch-comfyui.*,
    else the stock comfyui.* / run.*), falling back to running ``main.py`` with
    the install's own venv. Returns an absolute, quoted command string (run with
    *folder* as the working dir) or None when nothing recognizable is found.
    Absolute paths keep it cwd-independent and cross-platform (no PATH lookup,
    no bare-name resolution differences between cmd.exe and a POSIX shell)."""
    try:
        if not folder.is_dir():
            return None
    except OSError:
        return None
    names = _LAUNCHER_NAMES_WIN if os.name == "nt" else _LAUNCHER_NAMES_POSIX
    for name in names:
        p = folder / name
        if p.is_file():
            return f'"{p}"'
    py = _venv_python(folder)
    main = folder / "main.py"
    if py and main.is_file():
        return f'"{py}" "{main}"'
    return None


def comfy_runs_on_amd(api_url: str, timeout: float = 5.0) -> Optional[bool]:
    """Whether the ComfyUI at *api_url* runs on an AMD GPU, read from its
    ``/system_stats``: True when a reported device name names AMD or Radeon, or
    the reported torch is a ROCm build; False when it reports devices and none is
    AMD; None when the stats cannot be fetched or carry no device list."""
    try:
        with _open_system_stats(api_url, timeout) as resp:
            stats = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("could not read ComfyUI /system_stats at %s: %s", api_url, e)
        return None
    if not isinstance(stats, dict):
        return None
    system = stats.get("system")
    torch_version = system.get("pytorch_version") if isinstance(system, dict) else None
    if isinstance(torch_version, str) and "rocm" in torch_version.lower():
        return True
    devices = stats.get("devices")
    if not isinstance(devices, list) or not devices:
        return None
    for dev in devices:
        name = dev.get("name") if isinstance(dev, dict) else None
        if isinstance(name, str) and ("amd" in name.lower().split() or "radeon" in name.lower()):
            return True
    return False


def _amd_rocm_launch_env() -> Optional[dict]:
    """Child env for the ComfyUI launch with ROCm's bin on PATH, or None to inherit.

    ZLUDA's ``cublas64_11.dll`` / ``cusparse64_11.dll`` shims load rocBLAS / rocSPARSE
    from ``%HIP_PATH%\\bin`` at ``import torch`` time. A localm process spawned from a
    context that has only HIP_PATH set (not ROCm\\bin on PATH) would otherwise make a
    ZLUDA ComfyUI die importing torch (WinError 126 on cublas64_11.dll). No-op off
    Windows, without HIP_PATH, when the bin is missing, or when it is already on PATH.
    """
    import sys as _sys
    if _sys.platform != "win32":
        return None
    hip = os.environ.get("HIP_PATH")
    if not hip:
        return None
    rocm_bin = os.path.join(hip, "bin")
    if not os.path.isdir(rocm_bin):
        return None
    cur = os.environ.get("PATH", "")
    if any(rocm_bin.lower() == p.strip().lower() for p in cur.split(os.pathsep) if p):
        return None
    env = dict(os.environ)
    env["PATH"] = rocm_bin + os.pathsep + cur
    return env


# ---------------------------------------------------------------------------
#  Reactive __func__ shim: apply ONLY to a ComfyUI localm spawns
# ---------------------------------------------------------------------------
#
#  The fix is a localm-owned sitecustomize.py in comfy_shim/. localm never writes it
#  into the user's ComfyUI install: it only adds the shim DIRECTORY to the PYTHONPATH
#  of a ComfyUI process localm ITSELF spawns, so the interpreter auto-imports it and
#  patches the regression in memory. Default = off (no shim on PYTHONPATH). It turns
#  on only per the reactive offer: `enable_func_shim_once()` for this process, or the
#  persistent `comfy_func_shim` config for every future localm-spawned ComfyUI. If
#  localm did not spawn ComfyUI, the shim is simply absent.

# Process-local one-shot: "apply once" for this run without persisting a preference.
_func_shim_once = False


def comfy_shim_dir() -> Path:
    """The localm-owned directory holding the ComfyUI __func__ compatibility
    sitecustomize.py. Always inside the localm package, never in a ComfyUI folder."""
    return Path(__file__).resolve().parent / "comfy_shim"


def enable_func_shim_once() -> None:
    """Arrange for the NEXT ComfyUI that localm spawns to get the shim on its child
    PYTHONPATH, for this process only (does not persist a preference)."""
    global _func_shim_once
    _func_shim_once = True


def func_shim_enabled(cfg: Optional[dict] = None) -> bool:
    """Whether a ComfyUI localm spawns should get the shim on its child PYTHONPATH:
    the process one-shot, or the persistent ``comfy_func_shim`` config. Default off."""
    if _func_shim_once:
        return True
    if cfg is None:
        try:
            from localm.config import load_config
            cfg = load_config()
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("could not load config to check the comfy_func_shim setting; "
                         "the shim stays disabled for this spawn: %s", e)
            cfg = {}
    try:
        return bool(cfg.get("comfy_func_shim"))
    except AttributeError:
        return False


# MIOpen convolution find mode for a ComfyUI localm spawns: a convolution shape
# missing from MIOpen's find-db gets a solver without benchmarking every
# candidate. See test_child_env_sets_fast_miopen_find_mode.
COMFY_MIOPEN_FIND_MODE = "FAST"


def _discover():
    from localm import discover
    return discover


def comfy_child_env(cfg: Optional[dict] = None, *, names: Optional[list] = None) -> dict:
    """The environment for a ComfyUI process localm SPAWNS. Starts from the AMD/ROCm
    launch env (or the inherited env), and layers on three things when they apply:

    - ``MIOPEN_FIND_MODE`` set to ``COMFY_MIOPEN_FIND_MODE``, unless the inherited env
      already sets it. A CUDA (NVIDIA) torch build ignores it.
    - ONLY when the shim is enabled, PREPENDS the localm-owned shim dir to PYTHONPATH
      (preserving any pre-existing PYTHONPATH).
    - SHOWS it only the cards the person chose, the preferred one first
      (``discover.comfy_env``), for the managed instance and for a user's own ComfyUI
      alike. ComfyUI's placement nodes (``SelectModelDevice``/``SelectCLIPDevice``/
      ``SelectVAEDevice``) then choose among these. An argument of the launch command that
      names a card (``--cuda-device``, ``--default-device``) makes ComfyUI write
      ``CUDA_VISIBLE_DEVICES`` itself.

    Every card stays visible when the user configured no split and no main GPU, or when no
    torch-visible device can be named honestly. *names*, when given, receives the names of the cards it is
    shown (``discover.comfy_env``). Never writes anything to disk."""
    base = _amd_rocm_launch_env()

    shown = None
    try:
        shown = _discover().comfy_env(cfg, names=names)
    except Exception as e:
        # Do NOT silently spawn with no device: the swap gate reads combined free
        # VRAM while the model lands on one card. The launch is not failed over it -
        # that would break a working single-GPU setup - so this is surfaced as a
        # note and the launch continues.
        from localm.debuglog import logger
        logger.warning("could not resolve the chosen GPUs for the ComfyUI child env "
                       "(%s); it sees every card. On a multi-GPU box the media VRAM "
                       "check may not match the card ComfyUI uses.", e)

    shim_on = func_shim_enabled(cfg)
    env = base if base is not None else dict(os.environ)
    if "MIOPEN_FIND_MODE" not in env:
        env["MIOPEN_FIND_MODE"] = COMFY_MIOPEN_FIND_MODE
    if shim_on:
        shim = str(comfy_shim_dir())
        prev = env.get("PYTHONPATH", "")
        # Avoid a duplicate entry if we are re-spawning a ComfyUI that already had it.
        if prev.split(os.pathsep)[:1] == [shim]:
            env["PYTHONPATH"] = prev
        else:
            env["PYTHONPATH"] = shim + (os.pathsep + prev if prev else "")
    env.update(shown or {})
    return env


# The ComfyUI processes localm itself launched, keyed by api_url, so localm can
# terminate/restart the one IT spawned (and never a ComfyUI the user started
# themselves - only our own handles are here). Guarded by a lock because a launch
# and a stop can race across request threads.
import threading as _threading

# The longest each request or wait of stopping one ComfyUI can take.
_INTERRUPT_TIMEOUT_S = 10.0
_FREE_TIMEOUT_S = 30.0
_ALIVE_TIMEOUT_S = 2.0
_TREE_KILL_TIMEOUT_S = 15.0
_TREE_WAIT_S = 10.0


def exit_budget_s() -> float:
    """The seconds stopping the ComfyUI instances localm launched can take at
    exit: per instance, the abort requests, the VRAM free, the liveness check and
    the process-tree kill."""
    with _spawned_lock:
        count = len(_spawned_procs)
    per = (2 * _INTERRUPT_TIMEOUT_S + _FREE_TIMEOUT_S + _ALIVE_TIMEOUT_S
           + max(_TREE_KILL_TIMEOUT_S, 2 * _TREE_WAIT_S))
    return count * per


_spawned_procs: dict = {}
_spawned_lock = _threading.Lock()


def _remember_spawned(api_url: str, proc) -> None:
    with _spawned_lock:
        _spawned_procs[api_url] = proc
    clear_comfy_device_error(api_url)


def _take_spawned(api_url: str):
    """Pop and return the proc localm launched for *api_url*, or None."""
    with _spawned_lock:
        return _spawned_procs.pop(api_url, None)


def _left_running(pid: Optional[int], since: float) -> bool:
    """True when the start file that ran as *pid* from *since* (epoch seconds) on and has ended left
    a program running: on POSIX a member of its process group, on Windows a process it started.
    False when that cannot be read."""
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        if os.name != "nt":
            os.killpg(pid, 0)
            return True
        import psutil
        return any(p.info["ppid"] == pid and (p.info["create_time"] or 0) >= since - 1
                   for p in psutil.process_iter(["ppid", "create_time"]))
    except Exception:
        return False


def stop_all_spawned_comfy() -> int:
    """Stop every ComfyUI instance localm itself launched - image/music/video
    can each point at a different api_url, so this is the "all of them" form
    of stop_comfy() for a full server stop/restart. Returns how many were
    stopped. Best-effort per instance: one instance's stop failure does not
    block the others."""
    with _spawned_lock:
        api_urls = list(_spawned_procs.keys())
    stopped = 0
    for api_url in api_urls:
        try:
            ok, _ = stop_comfy(api_url)
            if ok:
                stopped += 1
        except Exception:
            pass
    return stopped


# api_url -> (pid, written, reason) of the launch record write for the ComfyUI
# this process launched there.
_record_outcomes: dict[str, tuple] = {}


def launch_record_outcome(api_url: str) -> Optional[tuple[bool, str]]:
    """``(written, reason)`` of the launch record for the ComfyUI this process
    launched at *api_url* and still holds (see
    ``comfy_launch_record.write_record``), or None when this process holds no
    running ComfyUI there."""
    api_url = api_url.rstrip("/")
    pid = spawned_pid(api_url)
    outcome = _record_outcomes.get(api_url)
    if pid is None or outcome is None or outcome[0] != pid:
        return None
    return bool(outcome[1]), str(outcome[2])


def spawned_pid(api_url: Optional[str] = None) -> Optional[int]:
    """The PID of the ComfyUI localm launched for *api_url* if it is still ours
    and running, else None (localm did not launch it, or it has exited)."""
    api_url = (api_url or default_api_url()).rstrip("/")
    with _spawned_lock:
        proc = _spawned_procs.get(api_url)
    if proc is None:
        return None
    try:
        return proc.pid if proc.poll() is None else None
    except Exception:
        return None


def is_own_comfy_process(api_url: str, pid: Optional[int]) -> bool:
    """True when *pid* is the ComfyUI process localm launched for *api_url* or
    one of its descendants: the same process tree ``stop_comfy`` ends. On
    Windows a venv ``python.exe`` is a launcher whose child is the interpreter
    that listens on the port, so the listener is a descendant of the handle."""
    if not pid:
        return False
    root = spawned_pid(api_url)
    if root is None:
        return False
    if pid == root:
        return True
    try:
        import psutil
        return any(c.pid == pid for c in psutil.Process(root).children(recursive=True))
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("could not read the process tree of ComfyUI pid %s: %s", root, e)
        return False


def comfy_port_holder(api_url: str, timeout: float = 1.0) -> Optional[dict]:
    """Who holds the TCP port of a local *api_url*, or ``None``.

    ``None`` when *api_url* is not a loopback address, the port is free, or the
    probe could not connect. Otherwise ``{"port": int, "pid": int | None,
    "name": str | None, "localm_launched": bool}``: something accepts
    connections there, ``pid`` and ``name`` identify the listener when the OS
    lets this account see them, and ``localm_launched`` is
    ``is_own_comfy_process(api_url, pid)``. Never raises, never signals a
    process. Callers use it after the ``/system_stats`` probe failed, so a
    holder means a process that accepts a
    connection but does not answer ComfyUI's API."""
    import socket
    try:
        parts = urllib.parse.urlsplit(api_url)
        host = (parts.hostname or "").lower()
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return None
    from localm.bindhost import is_local_dial_host, self_connect_host
    if not is_local_dial_host(host):
        return None
    probe_host = self_connect_host(host)
    try:
        with socket.create_connection((probe_host, port), timeout=timeout):
            pass
    except OSError:
        return None
    holder: dict = {"port": port, "pid": None, "name": None, "localm_launched": False}
    try:
        import psutil
        for conn in psutil.net_connections(kind="tcp"):
            if (conn.laddr and conn.laddr.port == port and not conn.raddr
                    and conn.pid):
                holder["pid"] = conn.pid
                try:
                    holder["name"] = psutil.Process(conn.pid).name()
                except psutil.Error:
                    pass
                break
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("could not identify the listener on port %s: %s", port, e)
    holder["localm_launched"] = is_own_comfy_process(api_url, holder["pid"])
    return holder


def comfy_port_held_message(api_url: str, holder: dict, *,
                            ownership_unknown: bool = False) -> OwnerText:
    """The user-facing sentence for a ``comfy_port_holder`` result, worded by
    whether the holder is the ComfyUI localm launched (``localm_launched``).
    With *ownership_unknown*, a holder that is not localm's is described as one
    localm has no record of starting, rather than one localm did not start."""
    who = "another process"
    if holder.get("pid"):
        name = f" ({holder['name']})" if holder.get("name") else ""
        who = f"process {holder['pid']}{name}"
    public = ("Another program is using the address of ComfyUI and does not answer "
              "as ComfyUI. Only the person who runs this LocaLM can fix this.")
    if holder.get("localm_launched"):
        return OwnerText(
            f"Port {holder['port']} at {api_url} is still held by the ComfyUI "
            f"localm launched ({who}), which does not answer as ComfyUI. Stop it "
            "with: localm comfy stop, then try again.", public)
    started = ("localm has no record of starting it, so it will not stop it"
               if ownership_unknown else "localm did not start it and will not stop it")
    return OwnerText(
        f"Port {holder['port']} at {api_url} is held by {who}, which accepts "
        "connections but does not answer as ComfyUI (a ComfyUI that hung after "
        f"a GPU crash looks like this). {started}: end that process yourself, or "
        "point localm at another port: enter its address as \"ComfyUI API URL\" in "
        "Settings > Media.", public)


# ---------------------------------------------------------------------------
#  Serialize ensure_comfy()'s whole check-then-launch sequence per api_url.
#
#  Without this, two callers for the SAME api_url that both find ComfyUI down
#  (a generation submission racing the separate "Launch ComfyUI" button, both
#  reaching ensure_comfy() within milliseconds of each other, neither with
#  anything positive cached yet) each independently decide to spawn a process
#  and launch a SECOND ComfyUI with no --port/--database-url override to keep
#  them apart - they collide on the same default port and database lock, and
#  BOTH launches fail. The 5-second readiness cache (_CONFIRM_TTL_SECONDS
#  above) only de-duplicates a CONFIRMED-ALIVE result; it has nothing to offer
#  while both callers are independently still mid-launch. With this lock only
#  one caller per api_url reaches the spawn step at a time: a second caller
#  blocks until the first's whole attempt resolves (success or timeout), then
#  re-checks aliveness under the lock before ever considering a launch of its
#  own.
#
#  A caller reached via run_in_threadpool_bounded (imagine_comfy_launch, the
#  generate submission path) budgets ~comfy_launch_wait_seconds()+30s for its
#  OWN attempt, not for "queue behind someone else's attempt, THEN make my
#  own". If caller A's launch is slow and eventually fails (using its full
#  wait_seconds), a concurrent caller B can spend nearly all of ITS budget
#  waiting on this lock, then be ThreadCallTimeout'd shortly after finally
#  acquiring it - a "timed out" HTTP response even though (per
#  _threadpool_timeout.py's abandon_on_cancel=True contract) B's own launch
#  attempt keeps running to completion on the abandoned worker thread and may
#  still succeed moments later. A fast failure releases this lock quickly.
# ---------------------------------------------------------------------------

_launch_locks: dict = {}
_launch_locks_guard = _threading.Lock()


def _launch_lock_for(api_url: str) -> _threading.Lock:
    """The per-api_url lock serializing ensure_comfy()'s launch decision.
    Created on first use; never removed (one lock per distinct api_url this
    process ever launches for - unbounded only in the sense that the set of
    distinct api_urls a single process targets is itself small and stable)."""
    with _launch_locks_guard:
        lock = _launch_locks.get(api_url)
        if lock is None:
            lock = _threading.Lock()
            _launch_locks[api_url] = lock
        return lock


# ---------------------------------------------------------------------------
#  Surface ComfyUI's own console warnings
# ---------------------------------------------------------------------------
#
#  A node whose weights only PARTLY match the model (a LoRA with incompatible
#  key naming, a checkpoint with missing UNet/CLIP/VAE keys, ...) is not an
#  error to ComfyUI: it logs a `logging.warning(...)` line and the run
#  completes normally, so history_execution_error() never sees it and the
#  caller is told the generation succeeded. This is only observable at all
#  when localm itself launched the ComfyUI process (spawned_pid() is not
#  None) - a remote or already-running instance has no process here to read
#  from.
#
#  _COMFY_SILENT_PARTIAL_APPLY_PATTERNS covers ComfyUI's own comfy/*.py
#  logging.warning() calls of that shape (component weights partly/fully
#  unmatched, execution continues). Not exhaustive - a fork, a newer ComfyUI
#  release, or a custom node can log differently.
_COMFY_SILENT_PARTIAL_APPLY_PATTERNS = (
    ("lora key not loaded",
     "a LoRA patch key did not match the model and was skipped"),
    ("WARNING SHAPE MISMATCH",
     "a LoRA patch's tensor shape did not match; that layer's weight was not merged"),
    ("Calculate Weight Failed",
     "applying one of the model's weight patches failed"),
    ("patch type not recognized",
     "an unrecognized weight-patch type was skipped"),
    ("clip missing:",
     "some CLIP/text-encoder weights were not found in the checkpoint"),
    ("Missing VAE keys",
     "some VAE weights were not found in the checkpoint"),
    ("No VAE weights detected, VAE not initalized",
     "no VAE weights were found in the checkpoint at all"),
    ("unet missing:",
     "some UNet weights were not found in the checkpoint"),
    ("unet unexpected:",
     "the checkpoint has UNet weights ComfyUI's model definition does not expect"),
    ("missing controlnet keys:",
     "some ControlNet weights were not found in the checkpoint"),
    ("missing clip vision:",
     "some CLIP-vision encoder weights were not found"),
    ("missing audio encoder:",
     "some audio-encoder weights were not found"),
    ("unexpected audio encoder:",
     "the checkpoint has audio-encoder weights ComfyUI's model definition does not expect"),
)


# A CLIP text encoder loaded without its text_projection weight: ComfyUI fills
# it in itself and logs the key as missing.
_BENIGN_PARTIAL_APPLY_MARKER = "clip missing:"


def _is_benign_partial_apply_line(line: str) -> bool:
    """True when *line* reports only ``text_projection.weight`` as a missing CLIP
    key, with or without list brackets and quotes. A plain scan, linear in the
    line's length."""
    i = line.find(_BENIGN_PARTIAL_APPLY_MARKER)
    if i < 0:
        return False
    rest = line[i + len(_BENIGN_PARTIAL_APPLY_MARKER):].strip()
    if rest.startswith("["):
        rest = rest[1:]
    if rest.endswith("]"):
        rest = rest[:-1]
    rest = rest.strip()
    if rest.startswith("'"):
        rest = rest[1:]
    if rest.endswith("'"):
        rest = rest[:-1]
    return rest == "text_projection.weight"


def comfy_launch_log_path(api_url: str) -> Path:
    """Where ensure_comfy redirects a self-launched ComfyUI's stdout+stderr
    (see the launch block below), scoped to *api_url*.

    MUST be per-instance, not one shared path: image/video/music each resolve
    their OWN per-plugin comfy.api_url/workdir/launch_cmd (localm/plugins/
    media_config.py), so two independently self-launched ComfyUI instances can
    be alive at once. ensure_comfy() truncates this file on every fresh
    launch (open(..., "w")) - a single shared path would let one instance's
    launch truncate/interleave-corrupt another still-running instance's
    console log out from under it, and let comfy_console_warnings_since()
    silently misattribute one instance's real warning onto the other's
    generation record. A plain deterministic path (not tied to any one
    process handle), so a caller can locate it without having launched
    ComfyUI itself in this call - same api_url always maps to the same path."""
    from localm.config import home_dir
    import hashlib
    api_url = api_url.rstrip("/")
    suffix = hashlib.sha256(api_url.encode("utf-8")).hexdigest()[:12]
    return home_dir() / f"comfy-launch-{suffix}.log"


# api_url -> the open read end of a launch log that has no name any more.
# Guarded by _spawned_lock.
_nameless_logs: dict = {}


def _close_nameless_log(api_url: str) -> None:
    with _spawned_lock:
        reader = _nameless_logs.pop(api_url, None)
    if reader is not None:
        reader.close()


def _take_log_names_away(api_url: str) -> bool:
    """Leave no named launch log of *api_url*, nor the one before it, and while the server's
    mode is privacy none of any other address. A ComfyUI that still runs writes on into its
    file, localm reads it through a handle it keeps, and the system frees it once both have
    closed it. A name that stays is logged at WARNING; returns False when it is the one of
    *api_url*'s log."""
    from localm.audit import automatic_write_allowed
    from localm.config import home_dir
    from localm.debuglog import logger, open_shared
    mine, gone = comfy_launch_log_path(api_url), True
    with _spawned_lock:
        urls = {comfy_launch_log_path(url): url for url in [*_spawned_procs, api_url]}
    paths = [mine, mine.with_name(mine.name + ".prev")]
    if not automatic_write_allowed("server"):
        paths += set(home_dir().glob("comfy-launch-*.log*")) - set(paths)
    for path in paths:
        try:
            reader = open_shared(path)
        except FileNotFoundError:
            continue
        except OSError as e:
            reader, failed = None, e
        else:
            try:
                path.unlink(missing_ok=True)
                failed = None
            except OSError as e:
                failed = e
        if failed is None and path in urls:
            _close_nameless_log(urls[path])
            with _spawned_lock:
                _nameless_logs[urls[path]] = reader
        elif reader is not None:
            reader.close()
        if failed is not None:
            logger.warning("privacy mode: the file with ComfyUI's output could not be "
                           "deleted: %s", failed)
            gone = gone and path != mine
    return gone


def launch_log_hint(api_url: str) -> str:
    """" - see <file>" naming *api_url*'s launch log, "" when there is no such file."""
    path = comfy_launch_log_path(api_url)
    return f" - see {path.name}" if path.is_file() else ""


def _read_launch_log(api_url: str, offset: int = 0) -> Optional[bytes]:
    """What the launch log of *api_url* holds from *offset* on, or None when there is none
    or it cannot be read."""
    try:
        with _spawned_lock:
            reader = _nameless_logs.get(api_url)
            if reader is not None:
                reader.seek(offset)
                return reader.read()
        with open(comfy_launch_log_path(api_url), "rb") as f:
            f.seek(offset)
            return f.read()
    except OSError:
        return None


def _launch_log_tail(api_url: str, limit: int = 600) -> str:
    """The last *limit* chars of what the ComfyUI localm launched for *api_url* printed, ""
    when there is nothing or it cannot be read. Never raises."""
    text = (_read_launch_log(api_url) or b"").decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    return text if len(text) <= limit else "..." + text[-limit:]


@dataclass(frozen=True)
class ComfyConsoleTail:
    """Opaque token from comfy_console_tail_start, passed to
    comfy_console_warnings_since. Carries the spawned PID alongside the byte
    offset so the later read can verify it is still looking at the SAME
    process's log, not a same-api_url process that died and was relaunched
    in between (which truncates the log via ensure_comfy's "w" open and
    re-registers a NEW pid under the same _spawned_procs[api_url] key -
    checking liveness alone cannot tell those apart)."""
    offset: int
    pid: int


def comfy_console_tail_start(api_url: str) -> Optional[ComfyConsoleTail]:
    """Marks 'now' in the self-launched ComfyUI's console log, so a caller can
    later read only what it printed during one generation (see
    comfy_console_warnings_since). None when localm did not launch this
    ComfyUI itself, or the log does not exist - there is nothing to tail, and
    no offset would be meaningful.

    For work that leaves no diagnostic trace (audit.diagnostics_allowed) a log that has a
    name loses it first, whichever localm process launched that ComfyUI."""
    from localm.audit import diagnostics_allowed
    if not diagnostics_allowed():
        _take_log_names_away(api_url)
    pid = spawned_pid(api_url)
    if pid is None:
        return None
    log = _read_launch_log(api_url)
    return None if log is None else ComfyConsoleTail(offset=len(log), pid=pid)


def comfy_console_warnings_since(api_url: str,
                                 tail: Optional[ComfyConsoleTail]) -> tuple:
    """Human-readable warnings ComfyUI printed to its own console between
    *tail* (from comfy_console_tail_start, called before the prompt was
    submitted) and now, matched against _COMFY_SILENT_PARTIAL_APPLY_PATTERNS.
    Each returned string names the condition and, when it recurred, how many
    times (e.g. "a LoRA patch key did not match the model and was skipped
    (x152)").

    Returns (checked, warnings). ``checked`` is True ONLY when localm actually
    performed a real read of ComfyUI's console covering *tail*'s window - the
    caller should derive any "did we actually check" signal (e.g. a sidecar's
    comfy_console_checked field) from THIS, not from whether tail_start
    returned non-None earlier, because the process can die or be replaced for
    the same api_url in between the two calls. ``warnings`` is [] both when
    checked is True and nothing matched (a genuine clean read) and whenever
    checked is False (nothing to report). For a remote or pre-existing ComfyUI,
    checked is always False, because there is no local process to read from at
    all."""
    if tail is None:
        return False, []
    if spawned_pid(api_url) != tail.pid:
        # Not merely "not alive" - not the SAME process any more. Whether it
        # died outright or was replaced by a relaunch (which truncates the
        # log at tail.offset and hands the api_url key to a new pid), the
        # bytes at tail.offset in whatever now exists are not attributable to
        # the generation being asked about.
        return False, []
    new_bytes = _read_launch_log(api_url, tail.offset)
    if new_bytes is None:
        return False, []
    lines = [line for line in new_bytes.decode("utf-8", errors="replace").splitlines()
             if not _is_benign_partial_apply_line(line)]
    matches = []
    for substring, label in _COMFY_SILENT_PARTIAL_APPLY_PATTERNS:
        # Per-line, not a whole-buffer substring count: a pattern must occur
        # WITHIN one console line to count, so it cannot straddle two
        # unrelated lines a byte-offset read happened to butt together.
        # Residual risk: this does not prove the matched line came from
        # logging.warning() rather than, say, ComfyUI echoing a user-supplied
        # filename that happens to contain one of these substrings
        # verbatim. The label text
        # emitted is always the fixed catalogue string, never the matched
        # content, so a false match is a spoofed diagnostic, not an
        # injection.
        count = sum(line.count(substring) for line in lines)
        if count:
            matches.append(f"{label} (x{count})" if count > 1 else label)
    return True, matches


def _kill_process_tree(proc) -> None:
    """Terminate *proc* AND its children. On Windows the launcher we spawn is a
    `cmd /S /c "<bat>"` whose real ComfyUI (python) is a CHILD, so terminating the
    cmd alone would orphan it - use taskkill /T. On POSIX the child was started in
    its own session (start_new_session), so signal the whole process group."""
    import os as _os
    import signal as _signal
    import subprocess as _sp
    import sys as _sys
    from localm import sysprog as _sysprog
    pid = getattr(proc, "pid", None)
    if not pid:
        return
    from localm import comgr_temp
    comgr_temp.adopt_tree(pid)
    comgr_temp.watch()
    if _sys.platform == "win32":
        try:
            _sp.run([_sysprog.require("taskkill"), "/F", "/T", "/PID", str(pid)],
                    capture_output=True, timeout=_TREE_KILL_TIMEOUT_S)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        return
    # POSIX: signal the process group, then wait, then hard-kill the group.
    try:
        pgid = _os.getpgid(pid)
    except Exception:
        pgid = None
    # Signal a GROUP only when it is a real group created for this child. killpg
    # is kill(-pgid), so pgid 1 is the kill(2) BROADCAST to every process this
    # user may signal, and pgid 0 means our own group; either takes localm, and
    # on CI the whole runner, down with it. Falling back to None sends to the
    # recorded handle alone. See test_kill_process_tree_never_broadcasts.
    if pgid is not None and (pgid <= 1 or pgid == _os.getpgrp()):
        pgid = None
    try:
        if pgid is not None:
            _os.killpg(pgid, _signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=_TREE_WAIT_S)
        return
    except Exception:
        pass
    try:
        if pgid is not None:
            _os.killpg(pgid, _signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        pass


def stop_comfy(api_url: Optional[str] = None, *,
               ownership_unknown: bool = False) -> tuple[bool, str]:
    """Stop ComfyUI. Always aborts the in-flight render + clears the queue and
    frees VRAM first (graceful). Then, IF localm launched this ComfyUI,
    terminates the process tree localm spawned and removes its launch record
    (``comfy_launch_record``); if localm did NOT launch it, the process is left
    alone (only our own are killed) and the caller is told so.

    A port that localm did not launch and whose holder accepts connections but
    does not answer as ComfyUI is refused at once as ``(False, <held-port
    message>)``, before any abort request is sent: nothing is signalled and
    nothing is waited on.

    With *ownership_unknown*, a ComfyUI this process holds no handle on is
    described as one localm has no record of launching, rather than one localm
    did not launch."""
    api_url = (api_url or default_api_url()).rstrip("/")
    mark_comfy_dead(api_url)   # about to stop it either way - the next check must be real
    clear_comfy_device_error(api_url)
    if spawned_pid(api_url) is None and not _comfy_alive(api_url):
        holder = comfy_port_holder(api_url)
        if holder is not None:
            return False, comfy_port_held_message(api_url, holder,
                                                  ownership_unknown=ownership_unknown)
    interrupted = interrupt_comfy(api_url)         # abort render + clear queue
    freed = free_comfy_vram(api_url)
    proc = _take_spawned(api_url)
    if proc is None:
        if _comfy_alive(api_url, timeout=_ALIVE_TIMEOUT_S):
            mark_comfy_alive(api_url)   # localm did not launch it and did not stop it
            left = ("localm has no record of launching this ComfyUI, so its process "
                    "was left running - stop it where you started it, or end that "
                    "process yourself." if ownership_unknown else
                    "localm did not launch this ComfyUI, so its process was "
                    "left running - stop it where you started it.")
            if not interrupted:
                return False, ("ComfyUI did not accept the request to abort its "
                               "render, so a render may still be running. " + left)
            vram = ("Freed its VRAM." if freed else
                    "It did not free its VRAM (no /free on this build, or the "
                    "request failed).")
            return True, f"Aborted the in-flight render. {vram} {left}"
        return True, "ComfyUI is not running."
    _close_nameless_log(api_url)
    from localm.media import comfy_launch_record
    try:
        if proc.poll() is not None:
            comfy_launch_record.drop_pid(api_url, getattr(proc, "pid", None))
            return True, "The ComfyUI localm launched had already exited."
        _kill_process_tree(proc)
    except Exception as e:
        return False, OwnerText(f"Could not stop the ComfyUI localm launched: {e}",
                                "The ComfyUI that LocaLM launched could not be stopped.")
    comfy_launch_record.drop_pid(api_url, getattr(proc, "pid", None))
    return True, "Stopped the ComfyUI that localm launched."


_ADOPTED_EXIT_WAIT_S = 10.0


def stop_recorded_comfy(*, skip_live_owner: bool = False) -> list[tuple[str, bool, str, bool]]:
    """Stop each ComfyUI a localm process launched in this data dir, found by
    its launch record (:mod:`localm.media.comfy_launch_record`) rather than by
    a handle held in this process.

    A record whose process matches it is adopted into ``_spawned_procs`` and
    stopped by :func:`stop_comfy` (abort the render, clear the queue, free
    VRAM, end the process tree); the stop counts as done only once the process
    has exited, and the record is written back when it has not. A record whose
    process has exited is dropped silently. A record whose pid now belongs to a
    different process is dropped and reported, and that process is not
    signalled. A record that cannot be checked is reported as a failure and
    kept. With *skip_live_owner*, a record whose launching localm process is
    still running (or cannot be checked) is left to that process.

    Returns one ``(api_url, ok, message, covered)`` per record acted on or
    reported, in record order. ``covered`` is False for a dropped record whose
    pid is now a different process: nothing localm launched was found at that
    api_url."""
    from localm.media import comfy_launch_record as rec
    results: list[tuple[str, bool, str, bool]] = []
    for record in rec.read_records():
        api_url, pid = record["api_url"], record["pid"]
        if skip_live_owner and rec.owner_alive(record):
            continue
        state, handle = rec.adopt(record)
        if state == rec.GONE:
            rec.drop(record)
            continue
        if state == rec.MISMATCH:
            rec.drop(record)
            results.append((api_url, True,
                            f"The ComfyUI localm launched (process {pid}) has exited, "
                            f"and process {pid} is now a different program, so it was "
                            "left alone.", False))
            continue
        if state != rec.MATCH or handle is None:
            results.append((api_url, False,
                            f"localm launched ComfyUI as process {pid}, but could not "
                            "confirm that process is still that ComfyUI (this needs "
                            "psutil and permission to read the process), so nothing "
                            "was stopped.", True))
            continue
        _remember_spawned(api_url, handle)
        rec.drop(record)   # before the stop: a localm process waiting for this start reads it
        ok = False
        try:
            ok, message = stop_comfy(api_url)
            if ok and not handle.gone_within(_ADOPTED_EXIT_WAIT_S):
                ok, message = False, (f"Asked the ComfyUI localm launched (process {pid}) "
                                      "to stop, but it is still running.")
        finally:
            if not ok:
                rec.restore(record)
        results.append((api_url, ok, message, True))
    return results


_PORT_RELEASE_WAIT_S = 10.0
_PORT_RELEASE_POLL_S = 0.25


def _wait_for_port_release(api_url: str, seconds: float = _PORT_RELEASE_WAIT_S) -> bool:
    """Wait up to *seconds* for nothing to accept connections on the loopback
    port of *api_url*. True once the port is free (or *api_url* is not a
    loopback address), False when something still holds it after the wait."""
    deadline = time.monotonic() + seconds
    while True:
        if comfy_port_holder(api_url, timeout=0.5) is None:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_PORT_RELEASE_POLL_S)


def restart_comfy(api_url: Optional[str] = None, on_progress=None,
                  wait_seconds: Optional[int] = None,
                  launch_cmd: Optional[str] = None,
                  workdir: Optional[str] = None) -> tuple[bool, str]:
    """Stop the ComfyUI localm launched (if any), then launch a fresh one. When
    the target was not launched by localm and is still running after the
    stop, nothing is relaunched - only meaningful when localm has a launch
    command configured. A port held by a process localm did not launch that
    accepts connections but does not answer as ComfyUI is refused at once with
    ``(False, <held-port message>)``."""
    url = (api_url or default_api_url()).rstrip("/")
    # Also serializes this against a concurrent restart_comfy() on the same
    # url - without it, one caller's ownership read can race the other's
    # stop_comfy() pop. Released before ensure_comfy(), which acquires this
    # same non-reentrant lock itself.
    with _launch_lock_for(url):
        launched_by_us = spawned_pid(url) is not None
        stopped, stop_message = stop_comfy(url)
        if not launched_by_us and not stopped:
            return False, stop_message
        if launched_by_us:
            _wait_for_port_release(url)
        not_ours_and_still_alive = not launched_by_us and is_comfy_confirmed(url)
    if not_ours_and_still_alive:
        return True, (
            "Aborted the in-flight render, but localm did not launch this "
            "ComfyUI, so nothing was restarted - restart it where you started "
            "it."
        )
    return ensure_comfy(api_url=api_url, on_progress=on_progress,
                        wait_seconds=wait_seconds, launch_cmd=launch_cmd,
                        workdir=workdir)


def started_with_paths_file(api_url: str) -> bool:
    """Whether the running ComfyUI at *api_url* was started by localm with the file of its model
    folders (``comfy_own.with_paths_file``), as its launch record says. Never raises."""
    from localm.media import comfy_launch_record as rec
    from localm.models_folder import COMFY_PATHS_FILE
    record = rec.read_record(api_url)
    return (record is not None and any(COMFY_PATHS_FILE in word for word in record["cmdline"])
            and rec.adopt(record)[0] == rec.MATCH)


def _prepare_own_comfy(launch_cmd: str, workdir: Optional[str], cfg: dict, _say) -> str:
    """Before the person's own ComfyUI is started: make its link match the settings, bring
    a start script of an earlier LocaLM up to date (``comfy_own.renew_launcher``) and
    give *launch_cmd* the file of the model folders (``comfy_own.with_paths_file``).
    Returns the command to run; what could not be written is said and leaves it
    unchanged."""
    from localm.media import comfy_own
    for problem in comfy_own.sync_link(cfg).problems:
        _say(OwnerText(f"Warning: {problem}", "Warning: the link to LocaLM's models is not as the "
                                              "settings say."))
    try:
        comfy_own.renew_launcher(launch_cmd, workdir)
    except OSError as e:
        _say(OwnerText(f"Warning: LocaLM's start script could not be brought up to date ({e}).",
                       "Warning: LocaLM's start script could not be brought up to date."))
    try:
        return comfy_own.with_paths_file(launch_cmd, workdir, cfg)
    except OSError as e:
        _say(OwnerText(f"Warning: the list of LocaLM's model folders could not be written ({e}); ComfyUI may not "
                       "list every model in LocaLM's folder.",
                       "Warning: ComfyUI may not list every model in LocaLM's folder."))
        return launch_cmd


def _is_managed_target(api_url: str, cfg: Optional[dict] = None) -> bool:
    """Whether *api_url* is localm's own managed ComfyUI and it is the one in
    use. Never raises."""
    try:
        from localm.media.managed_comfy import managed_comfy_active, managed_comfy_api_url
        return (managed_comfy_active(cfg)
                and api_url.rstrip("/") == managed_comfy_api_url().rstrip("/"))
    except Exception:  # noqa: BLE001
        return False


# api_url -> the registered-model section of the model paths file localm's own
# ComfyUI was launched with by this process.
_launched_model_folders: dict[str, list] = {}

# (api_url, model paths file) -> (listener pid, registered-model section of
# that file as it was before this process first rewrote it) for localm's own
# ComfyUI started by another process.
_observed_model_folders: dict[tuple[str, str], tuple[Optional[int], list]] = {}

# Beside the model paths file: the registered-model section it held when a
# localm process last launched its own ComfyUI, and when.
LAUNCH_RECORD = ".localm-launched-folders.json"

STALE_MODEL_FOLDERS = ("Models registered with localm since localm's ComfyUI started are "
                       "listed by it after a restart (run: localm comfy restart).")


def _write_launch_record(paths_file: Path, folders: list) -> None:
    """Record *folders* and the current time in :data:`LAUNCH_RECORD` beside
    *paths_file*. A write that fails is logged at WARNING. Never raises."""
    from localm.storekit import atomic_write
    record = paths_file.with_name(LAUNCH_RECORD)
    try:
        atomic_write(record, json.dumps({"time": time.time(), "folders": folders}))
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("managed ComfyUI: %s could not be written (%s); a localm process "
                       "that did not launch ComfyUI may not say when it needs a restart",
                       record, e)


def _read_launch_record(paths_file: Path) -> Optional[tuple[float, list]]:
    """``(time, folders)`` from :data:`LAUNCH_RECORD` beside *paths_file*, or
    None when it is missing or unreadable. Never raises."""
    try:
        data = json.loads(paths_file.with_name(LAUNCH_RECORD).read_text(encoding="utf-8"))
        when, folders = float(data["time"]), data["folders"]
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return None
    if not isinstance(folders, list) or not all(isinstance(f, str) for f in folders):
        return None
    return when, folders


def _process_start_time(pid: Optional[int]) -> Optional[float]:
    """When process *pid* started (seconds since the epoch), or None when that
    cannot be read. Never raises."""
    if not pid:
        return None
    try:
        import psutil
        return float(psutil.Process(pid).create_time())
    except Exception:  # noqa: BLE001
        return None


def _started_with_folders(api_url: str, paths_file: Path, on_disk: list) -> list:
    """The registered-model folders the running ComfyUI at *api_url* was
    started with:

    * the ones this process launched it with, while that process still runs;
    * else the ones in :data:`LAUNCH_RECORD`, when the process listening on the
      port started after a localm process wrote it;
    * else *on_disk* (the model paths file *paths_file* before this call
      rewrote it) as first seen for the listening process, recorded again when
      that process changes (a listener whose pid could not be read keeps the
      first record).

    Never raises."""
    if spawned_pid(api_url) is not None and api_url in _launched_model_folders:
        return _launched_model_folders[api_url]
    holder = comfy_port_holder(api_url)
    pid = holder.get("pid") if holder else None
    record = _read_launch_record(paths_file)
    started_at = _process_start_time(pid)
    if record is not None and started_at is not None and started_at >= record[0] - 2.0:
        return record[1]
    key = (api_url, str(paths_file))
    seen = _observed_model_folders.get(key)
    if seen is None:
        seen = (pid, on_disk)
    elif pid is not None and seen[0] is None:
        seen = (pid, seen[1])
    elif pid is not None and seen[0] != pid:
        seen = (pid, on_disk)
    _observed_model_folders[key] = seen
    return seen[1]


def _running_note(api_url: str) -> str:
    """``"ComfyUI is running."``, plus ``STALE_MODEL_FOLDERS`` when *api_url* is
    localm's own ComfyUI and the folders of the registered models, those in
    ``comfyui-models`` aside, differ from the ones it was started with (:func:`_started_with_folders`), on every call
    until it restarts. The file is rewritten for its next start."""
    if _is_managed_target(api_url):
        from localm.media.managed_comfy import (folders_beside_models_dir,
                                                managed_comfy_paths,
                                                refresh_extra_model_paths,
                                                registered_folders_in_file)
        on_disk = registered_folders_in_file()
        refresh_extra_model_paths()
        started = _started_with_folders(
            api_url, managed_comfy_paths().extra_model_paths, on_disk)
        if folders_beside_models_dir(started) != folders_beside_models_dir(registered_folders_in_file()):
            return "ComfyUI is running. " + STALE_MODEL_FOLDERS
    return "ComfyUI is running."


def comfy_launch_wait_seconds(cfg: Optional[dict] = None) -> int:
    """The wait budget ``ensure_comfy`` gives an unpinned launch: the
    configured ``comfy_launch_timeout`` (a ZLUDA/ROCm cold start compiles GPU
    kernels and can take minutes), falling back to 300s, floored at 30s.

    A CALLER that needs this budget ahead of time - a route wrapping
    ``ensure_available``/``restart_comfy`` in ``run_in_threadpool_bounded``
    needs a timeout at least this large, or it aborts a launch that is still
    legitimately progressing - reads the exact same number ``ensure_comfy``
    will actually wait. Pass an already-loaded *cfg* to avoid a second
    ``load_config()`` disk read when the caller already has one."""
    if cfg is None:
        from localm.config import load_config
        cfg = load_config()
    try:
        wait_seconds = int(cfg.get("comfy_launch_timeout") or 300)
    except (TypeError, ValueError):
        wait_seconds = 300
    return max(30, wait_seconds)


#: What a caller who is not the owner is told, by ``ComfyNotRunning`` reason.
_NOT_RUNNING_PUBLIC = {
    "held": "ComfyUI could not be started: another program is using its address. "
            "Only the person who runs this LocaLM can fix this.",
    "unsettled": "ComfyUI cannot be started now: a setup or an update of it is still "
                 "running or was interrupted.",
    "redirect": "ComfyUI could not be reached: the address set for it does not answer as "
                "ComfyUI. Only the person who runs this LocaLM can fix this.",
    "noStart": "ComfyUI is not running and LocaLM cannot start it. "
               "Only the person who runs this LocaLM can fix this.",
    "ended": "ComfyUI stopped with an error while it was starting. "
             "The person who runs this LocaLM can see why.",
    "stopped": "ComfyUI was stopped before it had finished starting.",
    "cannotStart": "The command that starts ComfyUI could not be run. "
                   "Only the person who runs this LocaLM can fix this.",
    "tooSlow": "ComfyUI did not answer in time. The first start can take longer, "
               "or ComfyUI has stopped with an error.",
}

#: The keys of a ``COMFY_MISSING_EVENT`` that only the owner gets.
_OWNER_FACTS = ("api_url", "command", "detail", "folder", "holder", "pid")


class ComfyNotRunning(OwnerText):
    """The text of a refused ``ensure_comfy``, and why ComfyUI is not running for a page that
    says it in its own words. ``facts`` holds ``reason``: ``held`` (the port is taken),
    ``unsettled`` (localm's own ComfyUI is not whole), ``redirect``, ``noStart`` (nothing to
    start it with; ``folder`` is the one that was searched, ``starters`` the file names looked
    for), ``ended`` (the start file stopped with the error ``code``), ``stopped`` (localm stopped it
    before it answered), ``cannotStart`` (``command``) or ``tooSlow`` (no answer after ``seconds``); ``own`` says that it was localm's own ComfyUI.
    It also has ``api_url``, and ``detail`` with the error or the end of ComfyUI's output where
    there is one. ``no_file`` says that a folder was searched and held nothing to start.
    *public* replaces the reason's words for a caller who is not the owner."""

    facts: dict

    def __new__(cls, text: str, reason: str = "", api_url: str = "", public: str = "", **facts):
        said = super().__new__(cls, text, public or _NOT_RUNNING_PUBLIC.get(
            reason, "ComfyUI could not be started."))
        said.facts = {"reason": reason, "api_url": api_url, **{k: v for k, v in facts.items() if v}}
        return said


COMFY_MISSING_EVENT = "comfy_missing"


def push_not_running(job, said: str) -> None:
    """Push the ``COMFY_MISSING_EVENT`` of a ``ComfyNotRunning`` *said* onto *job* ahead of
    its text line. Does nothing for any other text."""
    if isinstance(said, ComfyNotRunning):
        job.push(OwnerFields({"type": COMFY_MISSING_EVENT, **said.facts, "text": said},
                             owner_only=_OWNER_FACTS))


# api_url -> the choice of cards (card_use.choice) the ComfyUI launched there by this process has, None
# when its start command names a card itself.
_launched_choice: dict[str, Optional[tuple]] = {}
# api_url -> what LocaLM calls each card that ComfyUI was shown, in the order it counts them.
_launched_names: dict[str, list] = {}


def shown_card_names(api_url: str) -> list:
    """What LocaLM calls each card the ComfyUI at *api_url* counts, in its order (``gpu:0`` first), as they were when a
    LocaLM process started it. [] for one LocaLM did not start, and where it is not known."""
    from localm.media import comfy_launch_record as rec
    if spawned_pid(api_url) is not None and api_url in _launched_names:
        return list(_launched_names[api_url])
    record = rec.read_record(api_url)
    return list(record.get("names") or []) if record is not None and rec.adopt(record)[0] == rec.MATCH else []


def _cards_moved(api_url: str) -> bool:
    """Whether the ComfyUI localm launched at *api_url* has other cards than the ones chosen now and
    is idle: no other media job of this process runs and its queue is empty. One launched by a localm
    process that has ended (``comfy_launch_record``) is then taken over by this one."""
    from localm import card_use
    from localm.media import comfy_launch_record as rec
    from localm.vram import other_media_jobs
    since, record = _launched_choice.get(api_url), None
    if spawned_pid(api_url) is None:
        record = rec.read_record(api_url)
        since = None if record is None or rec.owner_alive(record) else record.get("cards")
    if not (card_use.moved(since) and other_media_jobs() == 0 and _comfy_queue_lists(api_url) == (False, False)
            and other_media_jobs() == 0):       # one that began while the queue was read
        return False
    if record is not None:
        state, handle = rec.adopt(record)
        if state != rec.MATCH or handle is None:
            return False
        _remember_spawned(api_url, handle)
        _launched_choice[api_url] = since
        _launched_names[api_url] = list(record.get("names") or [])
    return True


def ensure_comfy(api_url: Optional[str] = None, on_progress=None,
                 wait_seconds: Optional[int] = None,
                 launch_cmd: Optional[str] = None,
                 workdir: Optional[str] = None) -> tuple[bool, str]:
    """
    Make sure ComfyUI is reachable, launching it when configured.

    Used by every generator (image, music, video) from any caller - GUI,
    CLI, or the coder's generate_image tool. When ComfyUI is down and a launch
    command is configured, the command is started (optionally in *workdir*) and
    polled until the API answers.

    *launch_cmd* / *workdir* let a caller pass per-plugin config; when not given
    they fall back to the global ``comfy_launch_cmd`` / ``comfy_workdir`` config
    keys (kept for callers not yet migrated to per-plugin config).

    A ComfyUI localm launched that is idle is started again once other graphics cards
    were chosen (``_cards_moved``).

    Returns (ok, message); the message explains what to configure when
    nothing could be launched, and is a ``ComfyNotRunning`` whenever ok is False.

    The whole decide-then-launch sequence is serialized per api_url via
    _launch_lock_for() - see that lock's own module-level comment. The cheap
    aliveness checks below run BEFORE acquiring it, so a caller that finds
    ComfyUI already up never waits on anything.
    """
    def _say(text: str) -> None:
        if on_progress:
            try:
                on_progress(text)
            except Exception:
                pass

    api_url = (api_url or default_api_url()).rstrip("/")
    if comfy_device_error(api_url) is None and not _cards_moved(api_url):
        if is_comfy_confirmed(api_url):
            return True, _running_note(api_url)
        if _comfy_alive(api_url):
            mark_comfy_alive(api_url)
            return True, _running_note(api_url)
    mark_comfy_dead(api_url)

    with _launch_lock_for(api_url):
        # Re-check under the lock: another caller may have finished an entire
        # launch (or be mid-launch and about to succeed) while we were
        # waiting for it above - the classic double-checked pattern. Without
        # this a caller that waited through someone else's whole launch would
        # still go on to attempt a redundant one of its own.
        device_error = comfy_device_error(api_url)
        if device_error is not None and spawned_pid(api_url) is None:
            clear_comfy_device_error(api_url)
            device_error = None
        moved = _cards_moved(api_url)
        if device_error is None and not moved and (is_comfy_confirmed(api_url) or _comfy_alive(api_url)):
            mark_comfy_alive(api_url)
            return True, "ComfyUI is running."
        spent = 0.0
        if spawned_pid(api_url) is not None:
            recovery_started = time.monotonic()
            if device_error is not None:
                reason = f"a job hit a GPU error: {device_error}"
            elif moved:
                reason = ""
            else:
                reason = comfy_failure_detail(api_url, timeout=_RECOVERY_PROBE_S)
                if reason is None:
                    mark_comfy_alive(api_url)
                    return True, "ComfyUI is running."
            if moved and not reason:
                refused = _discover().missing_cards_refusal()
                if refused:
                    return False, refused
                _say("Other graphics cards were chosen, so ComfyUI starts again on them.")
            else:
                _say(OwnerText(f"The ComfyUI localm launched stopped working ({reason}); "
                               "restarting it.", "ComfyUI stopped working; restarting it."))
            stopped, message = _stop_own_comfy_for_relaunch(api_url)
            if not stopped:
                return False, message
            spent = time.monotonic() - recovery_started
        return _launch_and_wait(
            api_url, launch_cmd, workdir, wait_seconds, _say, already_spent=spent)


# How long the restart path asks a ComfyUI it launched whether it is healthy.
_RECOVERY_PROBE_S = 5.0


def _stop_own_comfy_for_relaunch(api_url: str) -> tuple[bool, str]:
    """End the process tree of the ComfyUI localm launched for *api_url* by its
    recorded handle, keep its console log as ``<log>.prev``, and wait for the
    port to be released. Caller must hold ``_launch_lock_for(api_url)``.

    Returns ``(True, "")`` once the port is free, or ``(False, ComfyNotRunning)`` naming
    the holder when the port is still held after the wait."""
    proc = _take_spawned(api_url)
    mark_comfy_dead(api_url)
    clear_comfy_device_error(api_url)
    if proc is not None:
        try:
            if proc.poll() is None:
                _kill_process_tree(proc)
        except Exception as e:
            return False, ComfyNotRunning(f"Could not stop the ComfyUI localm launched: {e}", "held", api_url,
                                          public="The ComfyUI that LocaLM launched could not be stopped.",
                                          detail=str(e))
        from localm.media import comfy_launch_record
        comfy_launch_record.drop_pid(api_url, getattr(proc, "pid", None))
    if not _wait_for_port_release(api_url):
        holder = comfy_port_holder(api_url)
        if holder is not None:
            return False, ComfyNotRunning(comfy_port_held_message(api_url, holder), "held", api_url,
                                          holder=holder.get("name"), pid=holder.get("pid"))
    try:
        log_path = comfy_launch_log_path(api_url)
        if log_path.is_file():
            os.replace(log_path, log_path.with_name(log_path.name + ".prev"))
    except OSError as e:
        from localm.debuglog import logger
        logger.debug("could not keep the previous ComfyUI launch log: %s", e)
    return True, ""


def _launch_and_wait(api_url: str, launch_cmd: Optional[str],
                     workdir: Optional[str], wait_seconds: Optional[int],
                     _say, already_spent: float = 0.0) -> tuple[bool, str]:
    """The actual decide-config / spawn / poll-until-up body of ensure_comfy(),
    split out so the lock in ensure_comfy() wraps it without needing to
    re-indent it. Always called with _launch_lock_for(api_url) already held -
    not meant to be called directly.

    *already_spent* is the seconds ensure_comfy() used stopping its own
    unhealthy ComfyUI first; it is taken off the launch wait so the whole call
    stays within the wait budget its bounded callers allow
    (``comfy_launch_wait_seconds`` plus their buffer). The wait never drops
    below one second."""
    import shlex
    import subprocess
    import sys as _sys
    import time as _t
    from localm.config import load_config
    from localm.media.managed_comfy import managed_comfy_paths, why_managed_comfy_is_unsettled

    cfg = load_config()

    # A localm-managed instance knows its own launch command - its
    # own venv + main.py, never the user's comfy_workdir/comfy_launch_cmd/
    # discovery (a raw managed checkout has no bundled launcher script for
    # discovery to find). Only applies when the CALLER did not already pass an
    # explicit workdir/launch_cmd of its own - same "caller override wins"
    # precedent default_api_url() already follows for the URL.
    managed_launch_cmd = None
    if workdir is None and not launch_cmd:
        try:
            from localm.media.managed_comfy import (
                managed_comfy_active, managed_comfy_launch_cmd, managed_comfy_workdir)
            if managed_comfy_active(cfg):
                # Atomic: only adopt the managed workdir if BOTH calls succeed.
                # Setting `workdir` from the first call and then having the
                # second raise would leave `workdir` pointed at the managed
                # folder with no matching launch_cmd, so the code below would
                # fall through to unrelated global-config/discovery logic
                # against that folder instead of a clean "not managed" outcome.
                managed_workdir = managed_comfy_workdir()
                managed_launch_cmd = managed_comfy_launch_cmd()
                workdir = managed_workdir
        except Exception:
            managed_launch_cmd = None

    if workdir and Path(workdir) == managed_comfy_paths().root:
        unsettled = why_managed_comfy_is_unsettled()
        if unsettled:
            return False, ComfyNotRunning(f"The managed ComfyUI cannot be started now: {unsettled}",
                                          "unsettled", api_url, detail=unsettled)

    # Resolve the ComfyUI folder (working dir): explicit arg / managed, then
    # config. It anchors both launcher discovery and the cwd a relative
    # launcher name runs from, so a bare "launch-comfyui.bat" works once the
    # folder is known.
    if workdir is None:
        workdir = cfg.get("comfy_workdir")

    # Resolve the launch command: explicit arg / managed, then config, then -
    # when the ComfyUI folder is known - auto-discover a launcher inside it
    # (the user's own launch-comfyui.bat, else the stock comfyui.bat / run.bat).
    # This is the "work with the install the user already has" path: pointing
    # localm at the ComfyUI folder is enough; naming a script is optional.
    if not launch_cmd:
        launch_cmd = managed_launch_cmd or cfg.get("comfy_launch_cmd")
    discovered = False
    if not launch_cmd and workdir:
        found = discover_launch_cmd(Path(workdir))
        if found:
            launch_cmd, discovered = found, True
    if not launch_cmd:
        redirect = _redirect_detail(api_url)
        if redirect:
            return False, ComfyNotRunning(
                f"The server at {api_url} is not answering as ComfyUI: {redirect}. "
                "Point localm at the address ComfyUI itself serves, without a proxy "
                "that redirects.", "redirect", api_url)
        return False, ComfyNotRunning(
            f"ComfyUI is not reachable at {api_url}.\n"
            "Point localm at your ComfyUI install so it can start it for you:\n"
            '  localm config comfy_workdir "<path-to-your-ComfyUI-folder>"\n'
            "localm then runs the launcher it finds there (your own "
            "launch-comfyui.bat, or the stock comfyui.bat / run.bat).\n"
            "To name a specific launcher instead of auto-detecting:\n"
            '  localm config comfy_launch_cmd "<path>\\launch-comfyui.bat"\n'
            "Or start ComfyUI yourself first (default http://127.0.0.1:8188); if it "
            "runs elsewhere, enter its address as \"ComfyUI API URL\" in Settings > Media.",
            "noStart", api_url, folder=str(workdir or ""), no_file=bool(workdir),
            starters=list(_LAUNCHER_NAMES_WIN if os.name == "nt" else _LAUNCHER_NAMES_POSIX))

    own = launch_cmd == managed_launch_cmd

    # Honour the configurable timeout when the caller did not pin one (see
    # comfy_launch_wait_seconds). The 30s floor applies unconditionally, even
    # to an explicitly-passed wait_seconds.
    if wait_seconds is None:
        wait_seconds = comfy_launch_wait_seconds(cfg)
    wait_seconds = max(30, wait_seconds)
    if already_spent > 0:
        wait_seconds = max(1, int(wait_seconds - already_spent))

    # Optionally start ComfyUI headless. Off by default; when
    # comfy_disable_auto_launch is set, append ComfyUI's
    # --disable-auto-launch so it does not pop open its own web page (localm has
    # its own GUI). Shared by image/music/video. The stock run_*.bat / comfyui.*
    # and a bare "python main.py" forward extra args to main.py; a launcher that
    # drops args simply ignores the flag (no error), so this stays non-breaking.
    if cfg.get("comfy_disable_auto_launch") and \
            "--disable-auto-launch" not in launch_cmd:
        launch_cmd = launch_cmd + " --disable-auto-launch"

    holder = comfy_port_holder(api_url)
    if holder is not None:
        return False, ComfyNotRunning(comfy_port_held_message(api_url, holder), "held", api_url,
                                      holder=holder.get("name"), pid=holder.get("pid"))

    told = None     # the folder of a ComfyUI of the person's own started with localm's model folders
    if _is_managed_target(api_url, cfg):
        from localm.media.managed_comfy import (managed_comfy_paths,
                                                refresh_extra_model_paths,
                                                registered_folders_in_file)
        _changed, problems = refresh_extra_model_paths(cfg)
        for problem in problems:
            _say(OwnerText(f"Warning: {problem}; ComfyUI may not list every registered model.",
                           "Warning: ComfyUI may not list every registered model."))
        _launched_model_folders[api_url] = registered_folders_in_file()
        _write_launch_record(managed_comfy_paths().extra_model_paths,
                             _launched_model_folders[api_url])
    elif not own:
        given, launch_cmd = launch_cmd, _prepare_own_comfy(launch_cmd, workdir, cfg, _say)
        told = workdir if launch_cmd != given else None

    _say(OwnerText(f"ComfyUI not running - launching: {launch_cmd}",
                   "ComfyUI is not running - starting it."))
    if discovered:
        _say(OwnerText(f"Found a ComfyUI launcher in {workdir}", "Found the ComfyUI launcher."))
    # The command is the user's own config value (their launcher script).
    # Windows gets the line as typed (cmdline.windows_line); a batch file through
    # `cmd /d /s /c "<line>"`, where /s strips the outer quotes and runs the line
    # verbatim. POSIX splits it with shlex.
    if not workdir:
        # No configured ComfyUI folder: fall back to the launcher file's own
        # folder so a .bat/.sh that uses paths relative to itself (ComfyUI +
        # ZLUDA) still works when the user gave an absolute launcher path.
        workdir = _derive_workdir_from_cmd(launch_cmd)
        if workdir:
            _say(OwnerText(f"Running the launcher from {workdir}",
                           "Running the ComfyUI launcher."))
    workdir = workdir or None
    if _sys.platform == "win32":
        line = cmdline.windows_line(launch_cmd)
        argv = f'cmd /d /s /c "{line}"' if cmdline.is_batch(cmdline.first_word(line)) else line
    else:
        argv = shlex.split(launch_cmd)
    refused = _discover().missing_cards_refusal()
    if refused:
        return False, refused
    cfg = load_config()     # with the numbers the chosen cards have now
    # Redirect the launcher's own stdout+stderr to a log file instead of
    # discarding them, so a ComfyUI that fails to start leaves its reason on
    # disk for the user (and for --debug-discoverable). Best-effort: fall back
    # to DEVNULL if the log cannot be opened, so launching still proceeds.
    # Opening in "w" mode TRUNCATES the file on every fresh spawn, which is
    # what lets comfy_console_warnings_since() trust that anything past a
    # given offset belongs to the currently-running process, not a stale run.
    # Scoped to api_url (comfy_launch_log_path) so a DIFFERENT self-launched
    # ComfyUI instance (image/video/music can each point at their own) never
    # shares - and truncates - this one's log. Without a diagnostic trace the
    # file loses its name before the launcher starts, or is not used.
    from localm.audit import diagnostics_allowed
    from localm.debuglog import open_shared
    launch_log_path = comfy_launch_log_path(api_url)
    _close_nameless_log(api_url)
    launch_out = subprocess.DEVNULL
    try:
        launch_out = open_shared(launch_log_path, write=True)
        if not diagnostics_allowed():
            if not _take_log_names_away(api_url):
                launch_out.close()
                launch_out = subprocess.DEVNULL
            launch_log_path = None
    except OSError:
        launch_log_path = None
    # Start the launcher in its OWN process group/session so the
    # whole ComfyUI tree (the launcher + the python it spawns) can later be
    # terminated together (see stop_comfy / _kill_process_tree). Harmless to the
    # normal run; only changes signal grouping.
    _popen_kw: dict = {}
    if _sys.platform == "win32":
        _popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        _popen_kw["start_new_session"] = True
    began = _t.time()
    from localm import card_use
    try:
        names: list = []
        own_card = _names_a_card(launch_cmd, workdir)
        _launched_choice[api_url] = None if own_card else card_use.choice()
        child_env = comfy_child_env(cfg, names=names)
        reorders = own_card or _names_a_card(launch_cmd, workdir, ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
        _launched_names[api_url] = [] if reorders else names
        proc = procs.start(argv, purpose="comfyui", cwd=workdir,
                         env=child_env,
                         stdout=launch_out,
                         stderr=subprocess.STDOUT,
                         **_popen_kw)
        _remember_spawned(api_url, proc)   # retain the handle so Stop can reach it
        from localm.media import comfy_launch_record
        _proc_pid = getattr(proc, "pid", None)
        _record_outcomes[api_url] = (
            _proc_pid, *comfy_launch_record.write_record(api_url, _proc_pid, _launched_choice[api_url],
                                                         _launched_names[api_url]))
        def _ended() -> Optional[ComfyNotRunning]:
            """Why ComfyUI cannot come up when its start file has stopped, else None. Code 0 and a
            start file that left a program running say nothing: ComfyUI may still come up."""
            if proc.poll() is None or proc.returncode == 0 or _left_running(_proc_pid, began):
                return None
            with _spawned_lock:
                stopped = _spawned_procs.get(api_url) is not proc
            # A stop from another localm process removes the launch record.
            if stopped or (_record_outcomes[api_url][1] and comfy_launch_record.read_record(api_url) is None):
                _take_spawned(api_url)
                return ComfyNotRunning("ComfyUI was stopped before it had finished starting.", "stopped", api_url)
            _take_spawned(api_url)         # it died; drop the dead handle
            comfy_launch_record.drop_pid(api_url, _proc_pid)
            detail = "" if launch_out == subprocess.DEVNULL else _launch_log_tail(api_url)
            _close_nameless_log(api_url)
            return ComfyNotRunning(
                f"ComfyUI launcher exited with code {proc.returncode}."
                + (f" Its captured output:\n{detail}" if detail else ""),
                "ended", api_url, code=proc.returncode, detail=detail, own=own)

        _t.sleep(0.5)
        if ended := _ended():
            return False, ended
    except Exception as e:
        return False, ComfyNotRunning(f"Could not launch ComfyUI ({launch_cmd}): {e}", "cannotStart", api_url,
                                      command=str(launch_cmd), detail=str(e), own=own)
    finally:
        # Close the PARENT's copy of the log handle on every path: the child
        # inherited its own dup'd descriptor, so leaving this open would leak a
        # file handle per launch (and on Windows hold a write lock the next
        # launch's re-open would contend with). DEVNULL is a sentinel, not a file.
        if hasattr(launch_out, "close"):
            launch_out.close()

    deadline = _t.monotonic() + wait_seconds
    last_said = 0.0
    while _t.monotonic() < deadline:
        if _comfy_alive(api_url):
            mark_comfy_alive(api_url)
            if told:
                from localm.media.comfy_own import note_start
                note_start(told)
            return True, "ComfyUI is up."
        if ended := _ended():
            return False, ended
        elapsed = wait_seconds - (deadline - _t.monotonic())
        if elapsed - last_said >= 15:
            _say(f"Waiting for ComfyUI… ({int(elapsed)}s)")
            last_said = elapsed
        _t.sleep(2)
    # Point the user at the captured launcher log (when we managed to open one):
    # a ComfyUI that died on startup wrote its own error there, not to the window.
    tail = "" if launch_out == subprocess.DEVNULL else _launch_log_tail(api_url)
    named = f" ({launch_log_path})" if launch_log_path else ""
    if tail:
        log_hint = f" The launcher's own output{named}:\n{tail}"
    elif launch_out != subprocess.DEVNULL:
        log_hint = f" The launcher wrote nothing to its log{named}."
    else:
        log_hint = ""
    redirect = _redirect_detail(api_url)
    if redirect:
        log_hint = f" The server at {api_url} {redirect}.{log_hint}"
    return False, ComfyNotRunning(
        f"ComfyUI did not come up within {launch_wait_text(wait_seconds)}. If it is "
        "just a slow first (ZLUDA / ROCm) start, raise 'ComfyUI launch timeout (s)' in "
        "Settings > Media (or run: localm config comfy_launch_timeout 600)."
        f"{log_hint}", "redirect" if redirect else "tooSlow", api_url, seconds=int(wait_seconds), detail=tail)


def launch_wait_text(seconds: float) -> str:
    """*seconds* as ``"45 seconds"`` under two minutes, else ``"N minutes"``
    (rounded down, never 0)."""
    seconds = int(seconds)
    if seconds < 120:
        return f"{seconds} seconds"
    return f"{seconds // 60} minutes"


def comfy_http_error_detail(e: urllib.error.HTTPError) -> str:
    """
    Human-readable detail from a ComfyUI /prompt error response.

    A 400 from /prompt means the workflow failed validation - not a
    connectivity problem. The response body is JSON naming the failing
    node and why (a model file missing from ComfyUI's models directory
    is the usual cause). Shared by image, music, and video generation.
    """
    try:
        body = json.loads(e.read().decode("utf-8", "replace"))
    except Exception:
        return f"HTTP {e.code}: {e.reason}"
    lines = []
    err = body.get("error") or {}
    if err.get("message"):
        msg = err["message"]
        if err.get("details"):
            msg += f" - {err['details']}"
        lines.append(msg)
    for node_id, info in (body.get("node_errors") or {}).items():
        cls = info.get("class_type") or f"node {node_id}"
        for ne in info.get("errors", []):
            msg = ne.get("message", "")
            if ne.get("details"):
                msg += f" ({ne['details']})"
            lines.append(f"{cls}: {msg}")
    return "\n".join(lines) or f"HTTP {e.code}: {e.reason}"


def _image_dimensions(path: Path) -> tuple[int, int]:
    """Return (width, height) from a PNG or JPEG without any external libs."""
    try:
        with open(path, "rb") as f:
            data = f.read(32)
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if data[:2] == b"\xff\xd8":
            # JPEG - scan for SOF0/SOF2 markers
            full = path.read_bytes()
            i = 2
            while i < len(full) - 8:
                if full[i] != 0xFF:
                    break
                marker = full[i + 1]
                length = int.from_bytes(full[i + 2:i + 4], "big")
                if marker in (0xC0, 0xC2):
                    h = int.from_bytes(full[i + 5:i + 7], "big")
                    w = int.from_bytes(full[i + 7:i + 9], "big")
                    return w, h
                i += 2 + length
    except Exception:
        pass
    return 1024, 1024


# Magic-byte signatures of the raster formats ComfyUI's LoadImage node reads.
# ((offset, bytes), ...) per format; WEBP and the RIFF family need a second
# window, hence the tuple-of-windows shape rather than a flat prefix list.
_IMAGE_SIGNATURES: tuple[tuple[tuple[int, bytes], ...], ...] = (
    ((0, b"\x89PNG\r\n\x1a\n"),),                  # PNG
    ((0, b"\xff\xd8\xff"),),                       # JPEG
    ((0, b"GIF87a"),),                             # GIF
    ((0, b"GIF89a"),),
    # BMP's signature really is only two bytes. That is weak in the abstract, but
    # not here: the threat is a caller naming SOMEONE ELSE'S file (auth.key, a
    # session store) to have it transmitted, and they control WHICH file, never
    # its first two bytes. A file that happens to start "BM" is not a file an
    # attacker can arrange to contain a secret.
    ((0, b"BM"),),                                 # BMP
    ((0, b"RIFF"), (8, b"WEBP")),                  # WebP
    ((0, b"II*\x00"),),                            # TIFF, little-endian
    ((0, b"MM\x00*"),),                            # TIFF, big-endian
)


# Magic-byte signatures of the audio and video containers ComfyUI's LoadAudio and
# LoadVideo nodes read (both decode through PyAV).
_AUDIO_SIGNATURES: tuple[tuple[tuple[int, bytes], ...], ...] = (
    ((0, b"RIFF"), (8, b"WAVE")),                  # WAV
    ((0, b"ID3"),),                                # MP3 with an ID3 tag
    ((0, b"\xff\xfb"),), ((0, b"\xff\xfa"),), ((0, b"\xff\xf3"),),
    ((0, b"\xff\xf2"),),                         # MP3 frame, with or without CRC
    ((0, b"\xff\xf1"),), ((0, b"\xff\xf9"),),      # AAC in ADTS
    ((0, b"fLaC"),),                               # FLAC
    ((0, b"OggS"),),                               # Ogg (Vorbis, Opus)
    ((4, b"ftyp"),),                               # MP4 / M4A
)
_VIDEO_SIGNATURES: tuple[tuple[tuple[int, bytes], ...], ...] = (
    ((4, b"ftyp"),),                               # MP4, MOV, M4V
    ((0, b"\x1a\x45\xdf\xa3"),),                   # Matroska, WebM
    ((0, b"RIFF"), (8, b"AVI ")),                  # AVI
    ((0, b"OggS"),),                               # Ogg
    ((0, b"GIF87a"),), ((0, b"GIF89a"),),          # animated GIF
)
_SIGNATURES_BY_KIND = {"audio": _AUDIO_SIGNATURES, "video": _VIDEO_SIGNATURES}
_FORMATS_BY_KIND = {
    "image": "PNG, JPEG, GIF, BMP, WebP or TIFF",
    "audio": "WAV, MP3, FLAC, Ogg or M4A",
    "video": "MP4, MOV, WebM, MKV, AVI, Ogg or GIF",
}


def looks_like_media(head: bytes, kind: str) -> bool:
    """True when *head* (the first bytes of a file) starts with the signature of
    a format ComfyUI's loader for *kind* ("image", "audio" or "video") reads."""
    if kind == "image":
        return looks_like_image(head)
    return any(all(head[off:off + len(sig)] == sig for off, sig in windows)
               for windows in _SIGNATURES_BY_KIND.get(kind, ()))


def looks_like_image(head: bytes) -> bool:
    """True when *head* (the first bytes of a file) starts with the signature of
    a raster image format ComfyUI can load."""
    return any(all(head[off:off + len(sig)] == sig for off, sig in windows)
               for windows in _IMAGE_SIGNATURES)


def _upload_image(image_path: Path, api_url: str) -> str:
    """Upload a local image to ComfyUI: :func:`upload_input` with kind "image"."""
    return upload_input(image_path, api_url, "image")


def upload_input(image_path: Path, api_url: str, kind: str = "image") -> str:
    """
    Upload a local image, audio or video file (*kind*) to ComfyUI via POST
    /upload/image, which stores any file in ComfyUI's input folder.

    Sent as ``localm-input-<sha256 prefix><extension>``, which is what
    ``remove_uploaded_input`` checks a file against before deleting it, and
    uploading the same image twice reuses one file. Returns the filename ComfyUI
    assigned (used in the LoadImage node); the reply is remote data, so it can be
    any string. Raises on failure.

    Sniffs the magic bytes FIRST, before reading the body or opening the socket.
    This upload TRANSMITS the file, and sanitize_comfy_url permits
    api_url to be a LAN or public host over plaintext http, so "whatever bytes
    the caller named" must never leave the machine. media/paths.py confines
    WHERE an HTTP caller's input_image may live; this is the choke point that
    also covers the CLI and the coder tool, for which that path policy does not
    apply. Both gates are needed: neither subsumes the other.
    """
    with open(image_path, "rb") as f:
        head = f.read(16)
    if kind not in _FORMATS_BY_KIND:
        raise ValueError(f"cannot upload a {kind!r} input to ComfyUI")
    if kind != "image" and not looks_like_media(head, kind):
        raise ValueError(
            f"{image_path.name} is not in a format this upload supports "
            f"({_FORMATS_BY_KIND[kind]} - detected from the file's own header, not "
            f"its extension); refusing to upload it to ComfyUI")
    if kind == "image" and not looks_like_image(head):
        # Does NOT say "is not an image": this allowlist is narrower than
        # "image". localm itself accepts .heic/.heif elsewhere (gui/web.py
        # _SHARE_IMAGE_EXTS, i.e. an ordinary iPhone photo), and those are
        # refused here because the backend's loader cannot be assumed to read
        # them. The message names the supported set instead.
        raise ValueError(
            f"{image_path.name} is not in a format this upload supports "
            f"(PNG, JPEG, GIF, BMP, WebP or TIFF - detected from the file's "
            f"own header, not its extension); refusing to upload it to ComfyUI")
    boundary = "LocalcoderUploadBoundary"
    img_bytes = image_path.read_bytes()
    if kind == "image":
        content_type = ("image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg")
                        else "image/png")
    else:
        content_type = "application/octet-stream"
    extension = "".join(c for c in image_path.suffix.lower() if c == "." or c.isalnum())
    upload_name = f"localm-input-{hashlib.sha256(img_bytes).hexdigest()[:32]}{extension}"

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{upload_name}"\r\n'
        f"Content-Type: {content_type}\r\n"
        f"\r\n"
    ).encode() + img_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        _comfy_route(api_url, "/upload/image"),
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    jobs = _TRACKED_JOBS.get()
    if jobs is not None:
        jobs.inputs.add(upload_name)
        jobs.uploading(api_url, upload_name)
    try:
        with _comfy_urlopen(req, timeout=30) as resp:
            from localm.jsonreply import loads as _json_loads
            result = _json_loads(resp.read().decode())
        name = result.get("name")
        if not name:
            raise RuntimeError(f"ComfyUI upload returned no filename: {result}")
    except Exception as e:
        if jobs is not None and _certainly_refused(e):
            jobs.uploads.pop(upload_name, None)
        raise
    if jobs is not None:
        jobs.uploads[str(name)] = jobs.uploads.pop(upload_name)
        jobs.inputs.add(str(name))
    return name


def _certainly_refused(error: Exception) -> bool:
    """Whether *error* proves that ComfyUI did not take what was sent to it."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code < 500
    return (isinstance(error, urllib.error.URLError)
            and isinstance(error.reason, (ConnectionRefusedError, socket.gaierror)))


# ---------------------------------------------------------------------------
#  Output containment
# ---------------------------------------------------------------------------
#
#  Default: localm LEAVES ComfyUI's own copies alone. A user may run ComfyUI for
#  its own gallery and legitimately want the generated files and the /history
#  entry, so deleting them is NOT the default. Containment is opt-in (the
#  comfy_delete_outputs config / a per-plugin delete_outputs), and privacy mode
#  forces it on (no trace anywhere). When enabled, after the artifact has been
#  fetched into localm's own location we clear ComfyUI's /history entry AND delete
#  its on-disk copy of the output. A source image we uploaded into input/ is removed
#  on every way out of the job, success or not (UploadedInputCopy).
#  Deleting files needs ComfyUI's output/ dir; when it cannot be resolved we
#  return a loud warning rather than silently leaving a copy the user asked to
#  remove. Shared by image, music, and video generation.

def _comfy_output_root(comfy_output_dir: Optional[str] = None, *,
                       api_url: Optional[str] = None,
                       comfy_workdir: Optional[str] = None) -> Optional[Path]:
    """The output/ directory of the ComfyUI at *api_url*, or None when it cannot
    be resolved.

    Order: localm's own ComfyUI's ``output`` folder when *api_url* is that
    instance, where none of the settings below applies; explicit arg,
    COMFY_OUTPUT_DIR env, the ``comfy_output_dir`` config key; then a derived
    ``output`` folder that exists, under *comfy_workdir* and after that under the
    ``comfy_workdir`` config key.

    ``comfy_output_dir`` (the arg, env var, and config key alike) is settable
    by a caller holding only the config:write scope - privileged, but NOT
    ADMIN (inference/routes/config.py's set_media_config ADMIN-gates
    launch_cmd/api_url/workdir but not this key). This is the
    READ-TIME choke point every caller of this function goes through, so the
    UNC/device guard belongs HERE rather than at each call site or only at
    the config-write boundary: confined_under() (used downstream by
    contain_comfy_artifacts) validates the RELATIVE path handed to it, never
    the base it is confined under, so a UNC-shaped base reaches its
    .resolve() call - the SMB dial - before any containment check can refuse
    it. A write-side check alone would also leave an ALREADY-PERSISTED config
    value unguarded, so read time is authoritative here rather than a backup
    for a config-write-side check."""
    if api_url:
        try:
            from localm.media.managed_comfy import (
                managed_comfy_api_url_if_active, managed_comfy_paths)
            if api_url.rstrip("/") == managed_comfy_api_url_if_active():
                return managed_comfy_paths().root / "output"
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("could not tell whether %s is localm's own ComfyUI (%s); "
                           "not resolving an output folder for it", api_url, e)
            return None
    cand = comfy_output_dir or os.environ.get("COMFY_OUTPUT_DIR")
    if not cand:
        try:
            from localm.config import load_config
            cfg = load_config()
            cand = cfg.get("comfy_output_dir")
            if not cand:
                for wd in (comfy_workdir, cfg.get("comfy_workdir")):
                    if wd and not is_unc_or_device_path(str(wd)):
                        derived = Path(wd) / "output"
                        if derived.is_dir():
                            return derived
        except Exception:
            return None
    if not cand:
        return None
    if is_unc_or_device_path(cand):
        # Fail safe, like the "cannot be resolved" case this function already
        # documents - but SURFACE it, since the caller's own "set the ComfyUI
        # output dir" warning would otherwise read as nothing being
        # configured, when something dangerous was.
        from localm.debuglog import logger
        logger.warning(
            "comfy_output_dir is a UNC or device path (%r) - refusing to use "
            "it as the ComfyUI output root; containment/cleanup will report "
            "it as unresolvable rather than dial it", cand)
        return None
    return Path(cand)


def clear_comfy_history(api_url: str, prompt_id: str) -> bool:
    """Remove this job from ComfyUI's /history (the Queue/History panel and
    gallery views read it). POST /history {"delete": [prompt_id]}. Best-effort;
    returns True when ComfyUI accepted the request."""
    if not prompt_id:
        return False
    try:
        body = json.dumps({"delete": [prompt_id]}).encode()
        req = urllib.request.Request(
            _comfy_route(api_url, "/history"), data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with _comfy_urlopen(req, timeout=10):
            return True
    except Exception:
        return False


def contain_comfy_artifacts(
    api_url: str,
    prompt_id: str,
    info: dict,
    *,
    comfy_output_dir: Optional[str] = None,
    comfy_workdir: Optional[str] = None,
    output_sha256: Optional[str] = None,
    delete_outputs: bool = False,
) -> str:
    """Optionally remove ComfyUI's own copies of a generation.

    By DEFAULT (delete_outputs=False) this is a no-op: ComfyUI keeps its /history
    entry and its on-disk output, because a user may run ComfyUI for its own
    gallery and want them. When the user opts in (or privacy mode forces no-trace),
    it clears the history entry and deletes ComfyUI's duplicate output. The source
    image of an img2img job is ``UploadedInputCopy``'s to remove.

    The output file is deleted only when its sha256 equals *output_sha256*, the
    value ``comfy_fetch_output`` returned for this job; a file of that name with
    other content stays where it is, and without *output_sha256* nothing is
    deleted.

    Returns a WARNING string when containment was requested but a copy could NOT
    be removed (so the user is told a copy remains), or "" otherwise."""
    if not delete_outputs:
        return ""   # keep ComfyUI's history + on-disk copy by default

    warnings: list = []
    if not clear_comfy_history(api_url, prompt_id):
        warnings.append(
            "ComfyUI's /history entry for this generation could not be cleared "
            "and remains visible in its Queue/History panel")
    root = _comfy_output_root(comfy_output_dir, api_url=api_url,
                              comfy_workdir=comfy_workdir)

    # Delete ComfyUI's on-disk copy of the output. type "temp" is auto-purged
    # by ComfyUI, so only a real "output" artifact needs removing.
    if (info.get("type") or "output") == "output":
        jobs = _TRACKED_JOBS.get()
        if jobs is not None:
            jobs.handle(prompt_id, info)
        if root is None:
            warnings.append(
                "a copy of this file remains in ComfyUI's output folder; localm "
                "cleared the ComfyUI history entry but cannot delete the file "
                "until you set the ComfyUI output dir (Settings -> Media, or: "
                "localm config comfy_output_dir <path>)")
        else:
            # `subfolder` and `filename` are parsed straight out of ComfyUI's
            # /history JSON - remote data. Nesting is legitimate here (that is
            # what `subfolder` IS), so this needs confined_under's nested form,
            # not confined_name.
            rel = "/".join(
                p for p in (str(info.get("subfolder", "") or ""),
                            str(info.get("filename", "") or "")) if p)
            try:
                copy = confined_under(root, rel)
            except ValueError:
                warnings.append(
                    f"ComfyUI returned an out-of-bounds output filename "
                    f"({rel!r}); its copy in ComfyUI's output folder was not "
                    f"removed")
            else:
                refusal = _delete_job_output(copy, output_sha256)
                if refusal:
                    warnings.append(refusal)

    return ("WARNING: " + "; ".join(warnings) + ".") if warnings else ""


class _TrackedJobs:
    """The ComfyUI jobs one :func:`run_leaving_nothing` call submitted, and what
    is known about the files each of them left. *private* says whether they are to
    leave nothing."""

    def __init__(self, private: Callable[[], bool]) -> None:
        self.private = private
        self.token = uuid.uuid4().hex
        self.notes: set[Path] = set()
        self.api_urls: dict[str, str] = {}
        self.unanswered: set[str] = set()
        self.unconfirmed = ""
        self.uploads: dict[str, str] = {}
        self.inputs: set[str] = set()
        self.outputs: dict[str, dict] = {}
        self.handled: set[tuple] = set()

    @staticmethod
    def _key(prompt_id: str, info: dict) -> tuple:
        return (prompt_id, info.get("type") or "output", str(info.get("subfolder") or ""),
                str(info.get("filename") or ""))

    def uploading(self, api_url: str, name: str) -> None:
        if self.private():
            self._note(api_url, "none yet")
        self.uploads[name] = api_url

    def submitting(self, api_url: str) -> str:
        """The id a private job about to be sent to *api_url* is to have there; "" for
        another job, whose request stays as it is."""
        if not self.private():
            return ""
        if held.CLOSING.is_set():
            raise RuntimeError("localm is stopping")
        prompt_id = str(uuid.uuid4())
        self._note(api_url, prompt_id)
        self.api_urls[prompt_id] = api_url
        self.unanswered.add(prompt_id)
        return prompt_id

    def accepted(self, sent_id: str, prompt_id: str) -> None:
        """ComfyUI has the job sent as *sent_id*, under *prompt_id*."""
        self.unanswered.discard(sent_id)
        self.api_urls[prompt_id] = self.api_urls.pop(sent_id)
        if prompt_id != sent_id:
            self._note(self.api_urls[prompt_id], prompt_id)

    def refused(self, sent_id: str) -> None:
        self.unanswered.discard(sent_id)
        del self.api_urls[sent_id]

    def note_if_private(self) -> bool:
        """Note what ComfyUI has of a job that is private now and was not when it was
        sent. Returns whether it is private."""
        if not self.private():
            return False
        if not self.notes:
            sent = list(self.api_urls.items())
            if self.unconfirmed:
                sent.append(("unknown", self.unconfirmed))
            for prompt_id, api_url in sent:
                self._note(api_url, prompt_id)
        return True

    def _note(self, api_url: str, prompt_id: str) -> None:
        parts = urllib.parse.urlsplit(api_url)
        note = held.note_comfy_job(
            self.token, f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}", prompt_id)
        if note is not None:
            self.notes.add(note)

    def forget_notes(self) -> None:
        for note in self.notes:
            held.forget_note(note)

    def finished(self, prompt_id: str, entry: dict) -> None:
        self.outputs[prompt_id] = entry.get("outputs") or {}

    def handle(self, prompt_id: str, info: dict) -> None:
        self.handled.add(self._key(prompt_id, info))

    def is_handled(self, prompt_id: str, info: dict) -> bool:
        return self._key(prompt_id, info) in self.handled


_live_jobs: list[_TrackedJobs] = []
_live_jobs_lock = threading.Lock()


def _input_in_use(name: str, by: Optional[_TrackedJobs]) -> bool:
    """Whether a running generation other than *by* sent ComfyUI the same image."""
    with _live_jobs_lock:
        return any(name in jobs.inputs for jobs in _live_jobs if jobs is not by)


_TRACKED_JOBS: contextvars.ContextVar[Optional[_TrackedJobs]] = contextvars.ContextVar(
    "localm_tracked_comfy_jobs", default=None)


_PRIVATE_STOP_WAIT_S = 10.0
_PRIVATE_ENTRY_WAIT_S = 2.0

_JOB_MARKER = "localm_job"


def run_leaving_nothing(job, *, comfy_output_dir: Optional[str] = None,
                        comfy_workdir: Optional[str] = None,
                        private: Callable[[], bool] = lambda: True,
                        clean: Optional[Callable[[bool], bool]] = None,
                        ) -> tuple[bool, str]:
    """Run *job* (a generation returning ``(ok, message)``) and, when *clean* (by
    default *private*) says so for its ``ok`` at its end, remove every file its ComfyUI
    jobs left in ComfyUI's output and temp folders, plus their history entries and the
    images sent to it, however it ended. Otherwise ComfyUI keeps what it has. *private*
    is asked while the job runs.

    The files are the ones ComfyUI lists for the job; each is deleted only when
    it is byte for byte what ComfyUI serves under that name. A finished
    generation whose output file stays becomes ``(False, "Output withheld:
    ...")``; anything else that stays is named in a WARNING line. An exception
    from *job* propagates after the removal. While localm is stopping, or after an
    exception, what stays is also reported at a later start
    (``held.note_comfy_job``)."""
    jobs = _TrackedJobs(private)
    with _live_jobs_lock:
        _live_jobs.append(jobs)
    try:
        return _run_tracked(job, jobs, clean or (lambda ok: private()), comfy_output_dir,
                            comfy_workdir)
    finally:
        with _live_jobs_lock:
            _live_jobs.remove(jobs)


def _run_tracked(job, jobs: _TrackedJobs, clean: Callable[[bool], bool],
                 comfy_output_dir: Optional[str], comfy_workdir: Optional[str],
                 ) -> tuple[bool, str]:
    token = _TRACKED_JOBS.set(jobs)
    try:
        ok, message = job()
    except BaseException:
        jobs.note_if_private()
        stay, other = (_remove_private_jobs(jobs, comfy_output_dir, comfy_workdir)
                       if clean(False) else ([], []))
        if stay or other:
            from localm.debuglog import logger
            logger.warning("%s", "; ".join(stay + other))
        else:
            jobs.forget_notes()
        raise
    finally:
        _TRACKED_JOBS.reset(token)
    if not clean(ok):
        jobs.forget_notes()
        return ok, message
    jobs.note_if_private()
    stay, other = _remove_private_jobs(jobs, comfy_output_dir, comfy_workdir)
    if not held.CLOSING.is_set() or not (stay or other):
        jobs.forget_notes()
    if stay and ok:
        return False, f"Output withheld: WARNING: {'; '.join(stay + other)}."
    if stay or other:
        message = _with_warning(message, f"WARNING: {'; '.join(stay + other)}.")
    return ok, message


def _remove_private_jobs(jobs: _TrackedJobs, comfy_output_dir: Optional[str],
                         comfy_workdir: Optional[str]) -> tuple[list, list]:
    """Remove what *jobs* left. Returns ``(reasons, other_reasons)`` for the output
    files, and for the temp files, uploaded images and history entries, that stay.
    Never raises an ``Exception``."""
    stay: list = []
    other: list = []
    if jobs.unconfirmed:
        other.append("ComfyUI did not confirm this job; if it runs there, its files and its "
                     "history entry stay")
    for sent_id in list(jobs.unanswered):
        try:
            reason = _find_unanswered(jobs, sent_id)
        except Exception as e:
            reason = f"({e})"
        if reason:
            jobs.refused(sent_id)
            other.append("ComfyUI did not confirm this job and "
                         f"{reason}; if it runs there, its files and its history entry stay "
                         f"(job {sent_id})")
    for prompt_id, api_url in jobs.api_urls.items():
        try:
            outputs = jobs.outputs.get(prompt_id)
            if outputs is None:
                outputs, reason = _unfinished_job_outputs(api_url, prompt_id)
                if reason:
                    stay.append(f"{reason}, so files of job {prompt_id} may remain in its "
                                "output or temp folder")
            root = _comfy_output_root(comfy_output_dir, api_url=api_url,
                                      comfy_workdir=comfy_workdir)
            for info in _listed_files(outputs):
                if jobs.is_handled(prompt_id, info):
                    continue
                jobs.handle(prompt_id, info)
                kind = info.get("type") or "output"
                if kind not in ("output", "temp"):
                    continue
                reason = _remove_listed_file(api_url, info, root, kind)
                if reason:
                    (other if kind == "temp" else stay).append(reason)
        except Exception as e:
            stay.append(f"files of this job may remain in ComfyUI's folders ({e})")
        if not clear_comfy_history(api_url, prompt_id):
            other.append("ComfyUI's history entry of this job, which holds the prompt, may "
                         f"remain (job {prompt_id})")
    for name, api_url in jobs.uploads.items():
        if _input_in_use(name, jobs):
            continue
        reason = remove_uploaded_input(api_url, name, comfy_output_dir=comfy_output_dir,
                                       comfy_workdir=comfy_workdir)
        if reason:
            other.append(reason)
    return list(dict.fromkeys(stay)), list(dict.fromkeys(other))


def _find_unanswered(jobs: _TrackedJobs, sent_id: str) -> str:
    """Look for the job sent as *sent_id*, whose reply did not arrive, in ComfyUI's
    queue and history (for ``_PRIVATE_STOP_WAIT_S``), and note it as accepted.
    Returns "" when it is found, else why not."""
    api_url = jobs.api_urls[sent_id]
    deadline = time.monotonic() + _PRIVATE_STOP_WAIT_S

    def mine(item) -> bool:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            return False
        extra = item[3] if len(item) > 3 else None
        return item[1] == sent_id or (isinstance(extra, dict)
                                      and extra.get(_JOB_MARKER) == sent_id)

    while True:
        items: list = []
        try:
            for path in ("/queue", "/history?max_items=64"):
                with _comfy_urlopen(_comfy_route(api_url, path), timeout=10) as response:
                    data = json.loads(response.read().decode("utf-8"))
                for key, value in data.items():
                    items += value if key.startswith("queue_") else [value.get("prompt")]
        except Exception as e:
            return f"its queue and history could not be read ({e})"
        for item in items:
            if mine(item):
                jobs.accepted(sent_id, str(item[1]))
                return ""
        if time.monotonic() >= deadline or held.CLOSING.is_set():
            return "it was not in its queue or history"
        time.sleep(0.25)


def _unfinished_job_outputs(api_url: str, prompt_id: str) -> tuple[dict, str]:
    """``(outputs, reason)``: the outputs ComfyUI lists for a job that did not
    finish, after stopping it and waiting (at most ``_PRIVATE_STOP_WAIT_S``) until
    it has left the queue and (at most ``_PRIVATE_ENTRY_WAIT_S``) until its history
    entry is there, and "" or why they may not be all."""
    unread = "ComfyUI could not be asked which files this job left"
    if not _comfy_job_stopped(api_url, prompt_id):
        return {}, "ComfyUI refused to stop this job"
    deadline = time.monotonic() + _PRIVATE_STOP_WAIT_S
    while True:
        lists = _comfy_queue_lists(api_url, prompt_id)
        if lists is None:
            return {}, unread
        if not any(lists):
            break
        if time.monotonic() >= deadline:
            return {}, ("ComfyUI was asked to stop this job and had not stopped it after "
                        f"{_PRIVATE_STOP_WAIT_S:g} s")
        time.sleep(0.25)
    deadline = time.monotonic() + _PRIVATE_ENTRY_WAIT_S
    try:
        while True:
            with _comfy_urlopen(_comfy_route(api_url, f"/history/{prompt_id}"), timeout=10) as response:
                entry = json.loads(response.read().decode("utf-8")).get(prompt_id)
            if entry is not None or time.monotonic() >= deadline:
                return (entry or {}).get("outputs") or {}, ""
            time.sleep(0.25)
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("reading the ComfyUI history entry of %s failed: %s", prompt_id, e)
        return {}, unread


def _listed_files(outputs: dict) -> list:
    """Every file info (a dict with a ``filename``) in a history entry's outputs."""
    return [item for node in outputs.values() if isinstance(node, dict)
            for value in node.values() if isinstance(value, list)
            for item in value if isinstance(item, dict) and item.get("filename")]


def _remove_listed_file(api_url: str, info: dict, root: Optional[Path], kind: str) -> str:
    """Delete the file *info* names in ComfyUI's *kind* ("output" or "temp") folder,
    the temp folder being the output folder's sibling. Returns "" once it is gone,
    else why it stays."""
    if root is None:
        return (f"a file of this job remains in ComfyUI's {kind} folder: localm cannot tell "
                "where that folder is until you set the ComfyUI output dir")
    rel = "/".join(p for p in (str(info.get("subfolder") or ""), str(info["filename"])) if p)
    try:
        copy = confined_under(root if kind == "output" else root.parent / "temp", rel)
    except ValueError:
        return (f"ComfyUI listed an out-of-bounds {kind} filename ({rel!r}); that file was "
                "not removed")
    try:
        digest = _comfy_file_sha256(api_url, info, kind)
    except Exception as e:
        if not copy.exists():
            return ""
        return f"a file of this job remains in ComfyUI's {kind} folder ({e})"
    if kind == "output":
        return _delete_job_output(copy, digest)
    reason = _delete_job_output(copy, digest)
    return reason and ("a preview of this job may remain in ComfyUI's temp folder until "
                       "ComfyUI restarts")


def _comfy_file_sha256(api_url: str, info: dict, kind: str) -> str:
    """The sha256 of the file ComfyUI serves for *info*."""
    params = urllib.parse.urlencode({"filename": info.get("filename"),
                                     "subfolder": info.get("subfolder") or "",
                                     "type": kind})
    digest = hashlib.sha256()
    with _comfy_urlopen(_comfy_route(api_url, f"/view?{params}"), timeout=60) as response:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# The name ``_upload_image`` sends, and ComfyUI's " (1)" form of it for a clash.
_UPLOADED_INPUT_NAME = re.compile(r"localm-input-([0-9a-f]{32})(?: \(\d+\))?(?:\.[^./\\]*)?")


def remove_uploaded_input(api_url: str, uploaded_input: str, *,
                          comfy_output_dir: Optional[str] = None,
                          comfy_workdir: Optional[str] = None) -> str:
    """Delete a source image ``_upload_image`` put in ComfyUI's input folder (the
    sibling of its output folder). Returns "" once it is deleted, else the reason a
    copy stays. Never raises for a filesystem error.

    *uploaded_input* is ComfyUI's own reply from /upload/image, so it is remote
    data driving an unlink. The file is deleted only when the name stays inside
    the folder, has the form localm sends, and the file's sha256 starts with the
    hash in that name; any other file stays."""
    root = _comfy_output_root(comfy_output_dir, api_url=api_url,
                              comfy_workdir=comfy_workdir)
    if root is None:
        return ("a copy of your input image remains in ComfyUI's input folder: localm "
                "cannot tell where that folder is until you set the ComfyUI output dir")
    name = str(uploaded_input)
    try:
        inp = confined_under(root.parent / "input", name)
    except ValueError:
        return (f"ComfyUI returned an out-of-bounds input filename ({name!r}); its "
                "copy in ComfyUI's input folder was not removed")
    sent = _UPLOADED_INPUT_NAME.fullmatch(name)
    if sent is None:
        return (f"a copy of your input image may remain in ComfyUI's input folder: "
                f"ComfyUI named it {name!r}, which is not a name localm sent, so that "
                "file was left alone")
    try:
        if not inp.is_file():
            return ("a copy of your input image may remain in ComfyUI's input folder: "
                    "it is not beside the output folder localm checked")
        with open(inp, "rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if not actual.startswith(sent.group(1)):
            return ("a copy of your input image may remain in ComfyUI's input folder: "
                    f"the file named {name!r} there holds different content, so it was "
                    "left alone")
        inp.unlink()
    except OSError as e:
        return f"a copy of your input image remains in ComfyUI's input folder ({e})"
    return ""


class UploadedInputCopy:
    """The input files one job uploaded to ComfyUI, removed however the job ends.

    *name* is one uploaded name, a list of them, or None; :meth:`add` records a
    name uploaded later. A no-op when nothing was uploaded or *delete_outputs* is
    off.
    The generator sets ``prompt_id`` once ComfyUI accepts the job.

    An unfinished job is stopped first: it is cancelled again if ComfyUI still lists
    it, and the copy is deleted once ComfyUI accepts the cancel. If ComfyUI refuses,
    the copy stays and the warning says so. A queue that cannot be read counts as
    stopped."""

    def __init__(self, name, api_url: str, *, delete_outputs: bool,
                 comfy_output_dir: Optional[str] = None,
                 comfy_workdir: Optional[str] = None) -> None:
        if isinstance(name, (list, tuple)):
            self.names = [str(n) for n in name if n]
        else:
            self.names = [str(name)] if name else []
        self.api_url = api_url
        self.delete_outputs = delete_outputs
        self.comfy_output_dir = comfy_output_dir
        self.comfy_workdir = comfy_workdir
        self.prompt_id: Optional[str] = None

    def run(self, job) -> tuple[bool, str]:
        """Call *job*, which returns ``(ok, message)``, then remove the copy. Returns
        ``(ok, message)`` with any removal warning appended. An exception from *job*
        propagates after the removal; a warning turns an ``Exception`` into a
        ``RuntimeError`` carrying both texts, and for anything else goes to the log."""
        try:
            ok, message = job()
        except BaseException as e:
            warning = self._remove(finished=False)
            if warning:
                if isinstance(e, Exception):
                    raise RuntimeError(f"{e}\n{warning}") from e
                from localm.debuglog import logger
                logger.warning("%s", warning)
            raise
        return ok, _with_warning(message, self._remove(finished=ok))

    @property
    def name(self) -> Optional[str]:
        """The first uploaded name, or None."""
        return self.names[0] if self.names else None

    def add(self, name: str) -> None:
        """Record one more uploaded file name to remove when the job ends."""
        if name:
            self.names.append(str(name))

    def _remove(self, *, finished: bool) -> str:
        """Remove every copy. *finished* False stops an unfinished job first.
        Returns WARNING lines, or "". Never raises an ``Exception``."""
        if not (self.names and self.delete_outputs):
            return ""
        return "\n".join(w for w in (self._remove_one(n, finished=finished)
                                      for n in dict.fromkeys(self.names)) if w)

    def _remove_one(self, name: str, *, finished: bool) -> str:
        jobs = _TRACKED_JOBS.get()
        if jobs is not None:
            jobs.uploads.pop(name, None)
        try:
            if (not finished and self.prompt_id
                    and not _comfy_job_stopped(self.api_url, self.prompt_id)):
                reason = ("ComfyUI did not stop this job, so a copy of your input "
                          "file stays in its input folder")
            elif _input_in_use(name, jobs):
                reason = ""
            else:
                reason = remove_uploaded_input(
                    self.api_url, name, comfy_output_dir=self.comfy_output_dir,
                    comfy_workdir=self.comfy_workdir)
        except Exception as e:
            reason = f"a copy of your input file may remain in ComfyUI's input folder ({e})"
        return f"WARNING: {reason}." if reason else ""


def _delete_job_output(copy: Path, expected_sha256: Optional[str]) -> str:
    """Delete *copy* when its sha256 equals *expected_sha256*. Returns "" once it
    is deleted, else the reason it stays. Never raises for a filesystem error."""
    set_folder = ("set the ComfyUI output dir (Settings -> Media, or: localm config "
                  "comfy_output_dir <path>) if your ComfyUI saves elsewhere")
    try:
        if not copy.is_file():
            return ("a copy of this file may remain in ComfyUI's output folder: it "
                    f"is not in the folder localm checked; {set_folder}")
        if expected_sha256 is None:
            return ("a copy of this file remains in ComfyUI's output folder: localm "
                    "has no checksum proving which file this job produced")
        with open(copy, "rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected_sha256:
            return ("a copy of this file may remain in ComfyUI's output folder: the "
                    "file with its name in the folder localm checked holds different "
                    f"content, so it was left alone; {set_folder}")
        copy.unlink()
    except OSError as e:
        return f"could not delete ComfyUI's copy of the output ({e})"
    return ""


def interrupt_comfy(api_url: str) -> bool:
    """Abort ComfyUI's currently running prompt and clear its queue (POST
    ``/interrupt`` + POST ``/queue {"clear": true}``).

    Best-effort, used to honour a user's Stop so a long media gen actually stops
    instead of running to completion. Shared by image, music, and video. Returns
    True when the interrupt was accepted."""
    ok = False
    try:
        req = urllib.request.Request(_comfy_route(api_url, "/interrupt"), data=b"", method="POST")
        with _comfy_urlopen(req, timeout=_INTERRUPT_TIMEOUT_S):
            ok = True
    except Exception:
        pass
    try:
        body = json.dumps({"clear": True}).encode()
        req = urllib.request.Request(
            _comfy_route(api_url, "/queue"), data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with _comfy_urlopen(req, timeout=_INTERRUPT_TIMEOUT_S):
            pass
    except Exception:
        pass
    return ok


def _comfy_queue_lists(api_url: str, prompt_id: Optional[str] = None) -> Optional[tuple[bool, bool]]:
    """``(running, pending)``: whether ``GET /queue`` lists *prompt_id* (None: any
    job) as running and as pending, or None when the queue cannot be read."""
    try:
        req = urllib.request.Request(_comfy_route(api_url, "/queue"))
        with _comfy_urlopen(req, timeout=10) as response:
            queue = json.loads(response.read().decode("utf-8"))
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("reading the ComfyUI queue for %s failed: %s", prompt_id, e)
        return None

    def _listed(key: str) -> bool:
        return any(prompt_id is None or len(item) > 1 and item[1] == prompt_id
                   for item in (queue.get(key) or []))

    return _listed("queue_running"), _listed("queue_pending")


def _comfy_post(api_url: str, path: str, body: dict) -> bool:
    try:
        req = urllib.request.Request(
            _comfy_route(api_url, path), data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with _comfy_urlopen(req, timeout=10):
            return True
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("ComfyUI POST %s failed: %s", path, e)
        return False


def _comfy_job_stopped(api_url: str, prompt_id: str) -> bool:
    """False only when ComfyUI still lists *prompt_id* and refuses a cancel. True
    when it is not listed, when the queue cannot be read, and when the cancel is
    accepted (the job may take a moment to leave the queue)."""
    for _ in range(2):
        lists = _comfy_queue_lists(api_url, prompt_id)
        if lists is None or not any(lists) or cancel_comfy_prompt(api_url, prompt_id):
            return True
    return False


def cancel_comfy_prompt(api_url: str, prompt_id: str) -> bool:
    """Stop ComfyUI's work on *prompt_id* only; other jobs, running or queued,
    are left alone. Best-effort; returns True when ComfyUI reports the prompt
    was running or pending and was cancelled.

    Uses ComfyUI's ``POST /api/jobs/{prompt_id}/cancel`` when it has one (it
    dequeues or interrupts that prompt in one step). A ComfyUI without that
    route gets ``GET /queue`` then a targeted ``POST /interrupt {"prompt_id"}``
    when it is running, or ``POST /queue {"delete": [...]}`` when it is pending,
    after which the queue is read again and a prompt that started meanwhile is
    interrupted."""
    try:
        req = urllib.request.Request(
            _comfy_route(api_url, f"/jobs/{urllib.parse.quote(prompt_id, safe='')}/cancel"),
            data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with _comfy_urlopen(req, timeout=10) as response:
            reply = json.loads(response.read().decode("utf-8") or "{}")
        if isinstance(reply, dict) and isinstance(reply.get("cancelled"), bool):
            return reply["cancelled"]
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("ComfyUI job cancel route for %s unavailable (%s); "
                     "using the queue", prompt_id, e)

    lists = _comfy_queue_lists(api_url, prompt_id)
    if lists is None:
        return False
    running, pending = lists
    done = False
    if running:
        done = _comfy_post(api_url, "/interrupt", {"prompt_id": prompt_id})
    if pending:
        done = _comfy_post(api_url, "/queue", {"delete": [prompt_id]})
        again = _comfy_queue_lists(api_url, prompt_id)
        if again is not None and again[0]:
            done = _comfy_post(api_url, "/interrupt", {"prompt_id": prompt_id})
    return done


def submit_unreachable(text: str) -> OwnerText:
    """*text*, the failure of a submission that did not reach ComfyUI, for the owner;
    anyone else is told only that ComfyUI could not be reached."""
    return OwnerText(text, "Could not connect to ComfyUI. Make sure ComfyUI is running.")


def _with_warning(message: str, warning: str) -> str:
    """Append a containment warning to a message when present. An ``OwnerText`` stays
    one: the warning, without paths, is added to its words for others too."""
    if warning and isinstance(message, OwnerText):
        return OwnerText(f"{message}\n{warning}",
                         f"{message.public}\n{scoped_path_scrubber()(warning)}")
    if warning and isinstance(message, ComfyModelsMissing):
        return ComfyModelsMissing(f"{message}\n{warning}", message.files)
    return f"{message}\n{warning}" if warning else message


# ---------------------------------------------------------------------------
#  Shared transport: queue -> poll -> download
# ---------------------------------------------------------------------------
#
#  The three generators (image / video / music) share the exact same ComfyUI
#  transport: POST /prompt to queue, poll /history until the job finishes (with
#  the same cancel handling, the same execution-error check, the same
#  last-poll-error tracking on timeout), then GET /view to fetch the artifact.
#  Only the medium-specific bits differ (which output keys to read, the wording
#  of each error, how progress is shown), so those stay in each generator and the
#  shared loop below takes them as parameters.

# Sentinel "kind" values returned by comfy_submit_prompt so the caller can build
# its own medium-specific error text without this helper hardcoding any.
SUBMIT_OK = "ok"
SUBMIT_NO_ID = "no_prompt_id"
SUBMIT_HTTP_ERROR = "http_error"
SUBMIT_URL_ERROR = "url_error"
SUBMIT_ERROR = "error"


_WORKFLOW_MODEL_INPUT_RE = re.compile(r"_name\d*$")
_MODEL_FILE_SUFFIXES = (".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin")


def workflow_model_names(workflow) -> list:
    """The distinct model files the API-format *workflow*'s node inputs name, in
    node order: a string input called ``*_name`` or ``*_name<N>`` that ends in a
    model file suffix. Never raises."""
    names: list = []
    for node in workflow.values() if isinstance(workflow, dict) else ():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        for key, value in inputs.items() if isinstance(inputs, dict) else ():
            if isinstance(value, str) and _WORKFLOW_MODEL_INPUT_RE.search(key) \
                    and value.lower().endswith(_MODEL_FILE_SUFFIXES) and value not in names:
                names.append(value)
    return names


def comfy_submit_prompt(api_url: str, workflow: dict, *, timeout: float = 10.0):
    """Queue *workflow* in ComfyUI (POST /prompt) and return ``(kind, value)``.
    An accepted job logs each model it names at INFO (``workflow_model_names``).

    ``kind`` is one of the ``SUBMIT_*`` sentinels:
      - ``SUBMIT_OK``        -> value is the prompt_id (str)
      - ``SUBMIT_NO_ID``     -> value is None (accepted but no prompt_id returned)
      - ``SUBMIT_HTTP_ERROR``-> value is the ``urllib.error.HTTPError``
      - ``SUBMIT_URL_ERROR`` -> value is the ``urllib.error.URLError``
      - ``SUBMIT_ERROR``     -> value is the ``Exception``

    The caller maps each kind to its own message text. The arms are tried in
    order: an HTTPError, a URLError, then a catch-all Exception.

    Inside a private :func:`run_leaving_nothing` the job carries an id and a marker
    chosen here, so it can be found when ComfyUI's reply does not arrive."""
    jobs = _TRACKED_JOBS.get()
    body: dict = {"prompt": workflow}
    sent_id = ""
    try:
        if jobs is not None:
            sent_id = jobs.submitting(api_url)
        if sent_id:
            body.update(prompt_id=sent_id, extra_data={_JOB_MARKER: sent_id})
        req = urllib.request.Request(
            _comfy_route(api_url, "/prompt"),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _comfy_urlopen(req, timeout=timeout) as response:
            prompt_id = json.loads(response.read().decode("utf-8")).get("prompt_id")
        if not prompt_id:
            if jobs is not None and not sent_id:
                jobs.unconfirmed = api_url
            return SUBMIT_NO_ID, None
        if jobs is not None and sent_id:
            jobs.accepted(sent_id, str(prompt_id))
        elif jobs is not None:
            jobs.api_urls[str(prompt_id)] = api_url
        from localm.debuglog import logger
        for name in workflow_model_names(workflow):
            logger.info("comfy: job uses model %s", name)
        return SUBMIT_OK, prompt_id
    except Exception as e:
        if jobs is not None and sent_id and _certainly_refused(e):
            jobs.refused(sent_id)
        elif jobs is not None and not sent_id:
            jobs.unconfirmed = "" if _certainly_refused(e) else api_url
        if isinstance(e, urllib.error.HTTPError):
            return SUBMIT_HTTP_ERROR, e
        return (SUBMIT_URL_ERROR if isinstance(e, urllib.error.URLError) else SUBMIT_ERROR), e


# Poll outcomes (the "status" element of comfy_poll_until_done's return).
POLL_CANCELLED = "cancelled"
POLL_EXEC_ERROR = "exec_error"
POLL_FINISHED = "finished"
POLL_TIMEOUT = "timeout"


def comfy_jobs_ahead(api_url: str, prompt_id: str, *,
                     timeout: float = 3.0) -> Optional[int]:
    """How many ComfyUI jobs must finish before *prompt_id* starts, read from
    ``GET /queue``: 0 while it runs, N while N jobs are running or queued ahead
    of it, None when the queue cannot be read or does not list it."""
    try:
        req = urllib.request.Request(_comfy_route(api_url, "/queue"))
        with _comfy_urlopen(req, timeout=timeout) as response:
            queue = json.loads(response.read().decode("utf-8"))
        running = queue.get("queue_running") or []
        pending = queue.get("queue_pending") or []
        if any(len(item) > 1 and item[1] == prompt_id for item in running):
            return 0
        mine = next((item[0] for item in pending
                     if len(item) > 1 and item[1] == prompt_id), None)
        if mine is None:
            return None
        return len(running) + sum(1 for item in pending
                                  if len(item) > 1 and item[0] < mine)
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("reading the ComfyUI queue failed: %s", e)
        return None


def comfy_wait_heartbeat(api_url: str, prompt_id: str, say, *,
                         every: float = 15.0):
    """An ``on_tick`` for :func:`comfy_poll_until_done` that reports the wait
    through ``say(text)``: "Waiting for ComfyUI to finish N other job(s)..."
    while the job is queued behind other work, "Rendering… (Ns elapsed)"
    otherwise. A change between the two is said at once; the same state is
    repeated at most every *every* seconds, rendering first at *every*. The
    queue is no longer read once the job has been seen running or after three
    reads in a row fail; a failed read keeps the last state."""
    state = {"kind": "rendering", "said": 0.0, "started": False, "misses": 0,
             "ahead": None}

    def _tick(elapsed: float) -> None:
        if not state["started"] and state["misses"] < 3:
            read = comfy_jobs_ahead(api_url, prompt_id, timeout=1.0)
            if read is None:
                state["misses"] += 1
            else:
                state["misses"] = 0
                state["ahead"] = read
                if read == 0:
                    state["started"] = True
        ahead = 0 if state["started"] else state["ahead"]
        if ahead:
            kind = f"queued:{ahead}"
            text = (f"Waiting for ComfyUI to finish {ahead} other "
                    f"job{'s' if ahead != 1 else ''}...")
        else:
            kind = "rendering"
            text = f"Rendering… ({int(elapsed)}s elapsed)"
        if kind != state["kind"] or elapsed - state["said"] >= every:
            state["kind"] = kind
            state["said"] = elapsed
            try:
                say(text)
            except Exception as e:
                from localm.debuglog import logger
                logger.debug("media progress callback raised: %s", e)
    return _tick


def comfy_poll_until_done(
    api_url: str,
    prompt_id: str,
    *,
    max_poll_seconds: float,
    cancel_check=None,
    on_tick=None,
    history_timeout: float = 5.0,
    sleep_seconds: float = 2.0,
):
    """Poll ComfyUI ``/history/<prompt_id>`` until the job finishes, is cancelled,
    errors, or times out. Returns ``(status, value)``:

      - ``POLL_CANCELLED``  -> value None. ``cancel_check()`` returned truthy; this
        helper has already issued ``cancel_comfy_prompt`` + ``clear_comfy_history``
        (inside a private :func:`run_leaving_nothing` the history is cleared there,
        after the files it lists are removed).
      - ``POLL_EXEC_ERROR`` -> value is the ``history_execution_error`` detail (str).
      - ``POLL_FINISHED``   -> value is the finished ``history[prompt_id]`` entry
        (dict); the caller reads its ``"outputs"`` for the medium's artifact.
      - ``POLL_TIMEOUT``    -> value is the last poll Exception (or None if none);
        this helper has already issued ``cancel_comfy_prompt``.

    ``on_tick(elapsed_seconds)`` is called once per iteration BEFORE the /history
    request (``elapsed_seconds`` is ``time.time() - start_time``), so the caller can
    drive its own progress UI."""
    import time
    start_time = time.time()
    last_poll_err: Optional[Exception] = None
    jobs = _TRACKED_JOBS.get()
    while time.time() - start_time < max_poll_seconds:
        private = jobs is not None and jobs.note_if_private()
        if cancel_check and cancel_check():
            cancel_comfy_prompt(api_url, prompt_id)
            if not private:
                clear_comfy_history(api_url, prompt_id)
            return POLL_CANCELLED, None
        if on_tick is not None:
            on_tick(time.time() - start_time)
        try:
            hist_req = urllib.request.Request(_comfy_route(api_url, f"/history/{prompt_id}"))
            with _comfy_urlopen(hist_req, timeout=history_timeout) as response:
                history = json.loads(response.read().decode("utf-8"))
            if prompt_id in history:
                entry = history[prompt_id]
                err = history_execution_error(entry)
                if err:
                    if is_comfy_device_error(err) and spawned_pid(api_url) is not None:
                        mark_comfy_device_error(api_url, err)
                    return POLL_EXEC_ERROR, err
                if jobs is not None:
                    jobs.finished(str(prompt_id), entry)
                return POLL_FINISHED, entry
        except Exception as e:
            # Keep retrying within the loop (ComfyUI may just be busy), but
            # remember the last failure so a crashed/unreachable ComfyUI is
            # distinguishable from a merely slow one if we time out below.
            last_poll_err = e
        time.sleep(sleep_seconds)
    cancel_comfy_prompt(api_url, prompt_id)
    return POLL_TIMEOUT, last_poll_err


def _output_infos(entry: dict, output_keys) -> list:
    """Every artifact info dict under *output_keys* in a finished ``/history``
    entry's outputs, saved files before ``temp`` previews, otherwise in node,
    key and list order."""
    found = [info for node_output in entry.get("outputs", {}).values()
             for key in output_keys for info in (node_output.get(key) or [])]
    return sorted(found, key=lambda info: info.get("type") == "temp")


def select_output_info(entry: dict, output_keys) -> Optional[dict]:
    """The artifact info dict to fetch from a finished ``/history`` entry: the
    first saved file under *output_keys*, else the first ``temp`` preview, else
    None.

    ``output_keys`` is the medium's save-node output keys, e.g. ``("images",)``
    for image, ``("videos", "gifs", "images")`` for video, ``("audio",)`` for
    music."""
    found = _output_infos(entry, output_keys)
    return found[0] if found else None


def unfetched_outputs_note(entry: dict, output_keys, chosen: Optional[dict]) -> str:
    """A sentence for the user when the workflow made more files of *chosen*'s
    type (saved, or ``temp`` preview) than the one fetched, else "" (also when
    nothing was fetched)."""
    if chosen is None:
        return ""
    same = [info for info in _output_infos(entry, output_keys)
            if info.get("type") == chosen.get("type")]
    if len(same) < 2:
        return ""
    return (f"The workflow made {len(same)} files; localm saved only one of them "
            f"({chosen.get('filename')}).")


# Video save node class -> the input that holds its frame rate.
_FPS_INPUTS = {"CreateVideo": "fps", "SaveWEBM": "fps", "SaveAnimatedWEBP": "fps",
               "SaveAnimatedPNG": "fps", "VHS_VideoCombine": "frame_rate"}


def set_video_fps(workflow: dict, fps) -> None:
    """Write *fps* into the frame rate input of the video save nodes that have one. Where
    in-between frames are added before only some of them, *fps* goes to the one that gets the
    most frames and the others get their share, so every file has the same length."""
    savers = _video_savers(workflow, None)
    most = max((factor for _own, factor in savers.values()), default=1)
    for nid, node in find_nodes_by_class(workflow, *_FPS_INPUTS):
        name = _FPS_INPUTS[node["class_type"]]
        if name in node.get("inputs", {}):
            node["inputs"][name] = _whole(fps * savers[nid][1] / most)


def _whole(value: float):
    """*value* as int when it is a whole number."""
    return int(value) if value == int(value) else float(value)


def adds_inbetween_frames(class_type: str) -> bool:
    """Whether a node of this class makes frames between the ones it is given, as many
    times more as its ``multiplier`` says: ComfyUI's own and those of
    ComfyUI-Frame-Interpolation ("RIFE VFI", "FILM VFI")."""
    return class_type == "FrameInterpolate" or class_type.endswith(" VFI")


def _video_savers(workflow: dict, workflow_inputs: Optional[dict]) -> dict:
    """``{node id: (fps, factor)}`` of the video save nodes (see :func:`video_rates`)."""
    def given(nid, name):
        own = (workflow_inputs or {}).get(str(nid))
        inputs = (workflow.get(nid) or {}).get("inputs") or {}
        return own[name] if isinstance(own, dict) and name in own else inputs.get(name)

    def number(value):
        if isinstance(value, list) and len(value) == 2:
            value = given(str(value[0]), "value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            return None
        return _whole(value)

    out = {}
    for nid, node in find_nodes_by_class(workflow, *_FPS_INPUTS):
        factor, seen, todo = 1, set(), [nid]
        while todo:
            cur = todo.pop()
            if cur in seen or not isinstance(workflow.get(cur), dict):
                continue
            seen.add(cur)
            if adds_inbetween_frames(str(workflow[cur].get("class_type"))):
                factor *= number(given(cur, "multiplier")) or 1
            todo += [str(v[0]) for v in (workflow[cur].get("inputs") or {}).values()
                     if isinstance(v, list) and len(v) == 2]
        out[nid] = (number(given(nid, _FPS_INPUTS[node["class_type"]])), factor)
    return out


def video_rates(workflow: dict, workflow_inputs: Optional[dict] = None) -> tuple:
    """``(fps, factor)`` of *workflow*, with the values of *workflow_inputs*
    (``{node_id: {input: value}}``) in place of its own: the frame rate its video save
    node writes, whole numbers as int, and how many times more frames the nodes before
    that save node make than are sampled. Of several save nodes the one with the highest
    factor counts. ``fps`` is None when no save node holds a positive number, itself or in
    the ``value`` of the node it is linked to."""
    savers = _video_savers(workflow, workflow_inputs).values()
    factor = max((f for _fps, f in savers), default=1)
    known = sorted((r for r in savers if r[0] is not None), key=lambda r: r[1], reverse=True)
    return (_whole(known[0][0] * factor / known[0][1]), factor) if known else (None, factor)


# The values ComfyUI's UNETLoader accepts for its weight_dtype input.
UNET_WEIGHT_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")


def apply_weight_dtype(workflow: dict, float_type: Optional[str]) -> Optional[str]:
    """Write *float_type* into ``weight_dtype`` of each UNETLoader in *workflow*.
    A no-op for None, "default" and any value not in ``UNET_WEIGHT_DTYPES``. Other
    loaders have no such input and are left as they are.

    Returns a note for the user when *float_type* is a value to apply but the
    workflow has no UNETLoader to take it (a GGUF or checkpoint loader), else None."""
    if float_type == "default" or float_type not in UNET_WEIGHT_DTYPES:
        return None
    written = 0
    for node in workflow.values():
        if node.get("class_type") == "UNETLoader":
            node.setdefault("inputs", {})["weight_dtype"] = float_type
            written += 1
    if written:
        return None
    return (f"The model weight dtype {float_type!r} from Settings -> Media applies to a "
            "UNETLoader node; this workflow loads its model another way, so the "
            "workflow's own precision is used.")


def weight_dtype_warning(float_type: Optional[str]) -> Optional[str]:
    """The note for a stored Model weight dtype ComfyUI would refuse, else None."""
    if not float_type or float_type in UNET_WEIGHT_DTYPES:
        return None
    return (f"Model weight dtype {float_type!r} is not one ComfyUI accepts, so the "
            "workflow's own value is used; choose another in Settings -> Media")


def comfy_fetch_output(api_url: str, info: dict, output_path: Path, *,
                       timeout: float) -> str:
    """Download a finished artifact from ComfyUI (GET /view?filename&subfolder&type)
    and write the bytes to *output_path* (creating parent dirs). Builds the query
    from *info*'s ``filename`` / ``subfolder`` / ``type`` (``type`` defaults to
    "output"). Returns the sha256 hex digest of the bytes ComfyUI served. Raises
    on any failure - the caller wraps it in its own error text."""
    params = urllib.parse.urlencode({
        "filename": info.get("filename"),
        "subfolder": info.get("subfolder", ""),
        "type": info.get("type", "output"),
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _comfy_urlopen(_comfy_route(api_url, f"/view?{params}"), timeout=timeout) as response:
        data = response.read()
    output_path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


from localm import instances as _instances  # noqa: E402

_instances.register_extra_wait("stop_all_spawned_comfy", exit_budget_s)
