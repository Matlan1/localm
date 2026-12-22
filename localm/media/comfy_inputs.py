# SPDX-License-Identifier: AGPL-3.0-or-later
"""Walks over a ComfyUI API-format workflow.

A workflow is ``{node_id: {"class_type": str, "inputs": {...}}}``; an input value
is a literal or a link ``[source_node_id, output_index]``. Every function here
takes an optional *info*, ComfyUI's ``/object_info`` map ``{class_type: spec}``.
With it the walks use the node specs (input types, output names, output nodes);
without it they use the static tables below. No function writes to the
workflow unless its name says so.
"""

from __future__ import annotations

from typing import TypeGuard, Optional

SAMPLER_CLASSES = (
    "KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced",
)

# Text inputs a typed prompt is written to, by class.
PROMPT_FIELDS: dict[str, tuple[str, ...]] = {
    "CLIPTextEncode": ("text",),
    "CLIPTextEncodeFlux": ("clip_l", "t5xxl"),
    "CLIPTextEncodeSDXL": ("text_g", "text_l"),
    "CLIPTextEncodeSDXLRefiner": ("text",),
    "CLIPTextEncodeSD3": ("clip_l", "clip_g", "t5xxl"),
    "CLIPTextEncodeHunyuanDiT": ("bert", "mt5xl"),
    "CLIPTextEncodeLumina2": ("user_prompt",),
    "TextEncodeQwenImageEdit": ("prompt",),
    "TextEncodeQwenImageEditPlus": ("prompt",),
}

# Text-holding nodes whose fields the caller writes by name (music tags/lyrics).
NAMED_TEXT_FIELDS: dict[str, tuple[str, ...]] = {
    "TextEncodeAceStepAudio": ("tags", "lyrics"),
    "TextEncodeAceStepAudio1.5": ("tags", "lyrics"),
}

# Conditioning nodes that end a trace: their output carries no prompt text.
TERMINAL_CONDITIONERS = frozenset({"ConditioningZeroOut"})

# Guiders whose inputs map to the positive and negative roles by name.
GUIDER_ROLE_INPUTS: dict[str, dict[str, tuple[str, ...]]] = {
    "DualCFGGuider": {"positive": ("cond1", "cond2"), "negative": ("negative",)},
    "BasicGuider": {"positive": ("conditioning",), "negative": ()},
}

# Conditioning input names used when /object_info is not available.
_COND_INPUT_NAMES = frozenset({
    "conditioning", "positive", "negative", "cond1", "cond2", "conditioning_1",
    "conditioning_2", "conditioning_to", "conditioning_from", "cond", "uncond",
})

# Latent input names used when /object_info is not available.
_LATENT_INPUT_NAMES = frozenset({"samples", "latent_image", "latent", "latents"})

# Output node classes used when /object_info is not available.
_OUTPUT_CLASSES = frozenset({
    "VHS_VideoCombine", "SaveImageWebsocket",
})

MODEL_FILE_EXTS = (".safetensors", ".ckpt", ".gguf", ".pt", ".pth", ".bin",
                    ".sft", ".onnx", ".pte")


_MAX_HOPS = 64

_OPPOSITE = {"positive": "negative", "negative": "positive"}


def is_link(value) -> TypeGuard[list]:
    """True when an input value is a ComfyUI link ``[source_node_id, output_index]``."""
    return (isinstance(value, list) and len(value) == 2
            and isinstance(value[0], (str, int)) and not isinstance(value[0], bool)
            and isinstance(value[1], int) and not isinstance(value[1], bool))


def link_source_id(node: dict, input_name: str) -> Optional[str]:
    """The source node id an input is wired to, or None when it is a literal."""
    if not isinstance(node, dict):
        return None
    inputs = node.get("inputs")
    value = inputs.get(input_name) if isinstance(inputs, dict) else None
    return str(value[0]) if is_link(value) else None


def _inputs(node) -> dict:
    inputs = node.get("inputs") if isinstance(node, dict) else None
    return inputs if isinstance(inputs, dict) else {}


def input_spec(info: Optional[dict], class_type: Optional[str], input_name: str) -> Optional[list]:
    """The ``/object_info`` entry ``[type_or_choices, meta?]`` of one input, or None."""
    spec = info.get(class_type) if isinstance(info, dict) else None
    io = spec.get("input") if isinstance(spec, dict) else None
    if not isinstance(io, dict):
        return None
    for section in ("required", "optional"):
        sec = io.get(section)
        if isinstance(sec, dict) and input_name in sec:
            entry = sec[input_name]
            if isinstance(entry, list) and entry:
                return entry
    return None


def input_type(info: Optional[dict], class_type: Optional[str], input_name: str) -> Optional[str]:
    """The io type of one input ("INT", "STRING", "COMBO", "CONDITIONING", ...), or None."""
    entry = input_spec(info, class_type, input_name)
    if entry is None:
        return None
    if isinstance(entry[0], list):
        return "COMBO"
    return entry[0] if isinstance(entry[0], str) else None


def combo_options(spec: Optional[dict], input_name: str) -> Optional[list]:
    """The literal choices of a combo input of one ``/object_info`` node spec, or
    None when the input is not a combo. Reads both shapes ComfyUI serves: v1
    ``[choices, meta?]`` and v3 ``["COMBO", {"options": choices, ...}]``."""
    entry = input_spec({"_": spec}, "_", input_name) if isinstance(spec, dict) else None
    if entry is None:
        return None
    if isinstance(entry[0], list):
        return [o for o in entry[0] if isinstance(o, str)]
    if isinstance(entry[0], str) and len(entry) > 1 and isinstance(entry[1], dict):
        opts = entry[1].get("options")
        if isinstance(opts, list):
            return [o for o in opts if isinstance(o, str)]
    return None


def _output_name(info: Optional[dict], class_type: Optional[str], slot: int) -> Optional[str]:
    spec = info.get(class_type) if isinstance(info, dict) else None
    names = spec.get("output_name") if isinstance(spec, dict) else None
    if isinstance(names, list) and 0 <= slot < len(names) and isinstance(names[slot], str):
        return names[slot].lower()
    return None


def _is_cond_input(info: Optional[dict], class_type: Optional[str], name: str) -> bool:
    t = input_type(info, class_type, name)
    if t is not None:
        return t == "CONDITIONING"
    return name in _COND_INPUT_NAMES


def _is_latent_input(info: Optional[dict], class_type: Optional[str], name: str) -> bool:
    t = input_type(info, class_type, name)
    if t is not None:
        return t == "LATENT"
    return name in _LATENT_INPUT_NAMES


def text_fields(node: dict, info: Optional[dict]) -> tuple[str, ...]:
    """The text inputs *node* holds: the static tables by class, else the node's
    STRING inputs per ``/object_info``. Empty when the node holds no text."""
    cls = node.get("class_type") if isinstance(node, dict) else None
    inputs = _inputs(node)
    for table in (PROMPT_FIELDS, NAMED_TEXT_FIELDS):
        if cls in table:
            return tuple(f for f in table[cls] if f in inputs)
    if isinstance(info, dict) and cls in info:
        return tuple(name for name in inputs
                     if input_type(info, cls, name) == "STRING"
                     and (isinstance(inputs[name], str) or is_link(inputs[name])))
    return ()


def _next_inputs(node: dict, slot: int, role: str, info: Optional[dict]) -> list:
    cls = node.get("class_type")
    inputs = _inputs(node)
    linked = [n for n, v in inputs.items() if is_link(v) and _is_cond_input(info, cls, n)]
    if not linked:
        return []
    if cls in GUIDER_ROLE_INPUTS:
        return [n for n in GUIDER_ROLE_INPUTS[cls].get(role, ()) if n in linked]
    out = _output_name(info, cls, slot)
    if out in linked:
        return [out]
    if role in linked:
        return [role]
    if len(linked) == 1:
        return linked
    return [n for n in linked if n != _OPPOSITE.get(role)]


def trace_text_nodes(workflow: dict, source, role: str, info: Optional[dict]) -> list:
    """The text-holding node ids that feed the conditioning link *source* on the
    *role* ("positive" or "negative") branch, primary first.

    The walk goes back through conditioning nodes: at each node it follows the
    input named like the node's output (``/object_info`` output_name), else the
    input named *role*, else the sole conditioning input, else every conditioning
    input except the opposite role, in input order (so a ConditioningCombine
    yields the text node of every branch). Guiders map roles by
    ``GUIDER_ROLE_INPUTS``. A ``TERMINAL_CONDITIONERS`` node, a dangling link, a
    visited node or more than 64 hops end the branch. Never writes."""
    found: list = []
    seen: set = set()

    def walk(link, depth: int) -> None:
        if depth > _MAX_HOPS or not is_link(link):
            return
        nid = str(link[0])
        node = workflow.get(nid)
        if not isinstance(node, dict) or nid in seen:
            return
        seen.add(nid)
        if text_fields(node, info):
            found.append(nid)
            return
        if node.get("class_type") in TERMINAL_CONDITIONERS:
            return
        inputs = _inputs(node)
        for name in _next_inputs(node, link[1], role, info):
            walk(inputs[name], depth + 1)

    walk(source, 0)
    return found


def sampler_text_nodes(workflow: dict, sampler_id: str, info: Optional[dict]) -> tuple[list, list]:
    """``(positive, negative)`` text-node ids of one sampler, through its guider
    when it has one. A node on the positive trace is never in the negative list."""
    sampler = workflow.get(str(sampler_id))
    inputs = _inputs(sampler)
    if is_link(inputs.get("guider")):
        pos = trace_text_nodes(workflow, inputs["guider"], "positive", info)
        neg = trace_text_nodes(workflow, inputs["guider"], "negative", info)
    else:
        pos = trace_text_nodes(workflow, inputs.get("positive"), "positive", info)
        neg = trace_text_nodes(workflow, inputs.get("negative"), "negative", info)
    return pos, [n for n in neg if n not in pos]


def prompt_targets(workflow: dict, node_ids: list, info: Optional[dict]) -> list:
    """``[(node_id, input_name)]`` a prompt is written to for the text nodes
    *node_ids*: each prompt field of ``PROMPT_FIELDS`` (or the node's STRING
    inputs per *info*); a field linked to another node resolves to that node's
    literal string input. ``NAMED_TEXT_FIELDS`` nodes are left to the caller."""
    targets: list = []
    for nid in node_ids:
        node = workflow.get(str(nid))
        if not isinstance(node, dict) or node.get("class_type") in NAMED_TEXT_FIELDS:
            continue
        for field in text_fields(node, info):
            value = _inputs(node).get(field)
            if isinstance(value, str):
                targets.append((str(nid), field))
            elif is_link(value):
                src_id = str(value[0])
                src = workflow.get(src_id)
                if not isinstance(src, dict):
                    continue
                for name, v in _inputs(src).items():
                    if isinstance(v, str) and (
                            input_type(info, src.get("class_type"), name) in (None, "STRING")):
                        targets.append((src_id, name))
                        break
    return targets


def _upstream_sampler(workflow: dict, sid: str, info: Optional[dict]) -> Optional[str]:
    seen = {sid}
    link = _inputs(workflow.get(sid)).get("latent_image")
    for _ in range(_MAX_HOPS):
        if not is_link(link):
            return None
        nid = str(link[0])
        node = workflow.get(nid)
        if not isinstance(node, dict) or nid in seen:
            return None
        if node.get("class_type") in SAMPLER_CLASSES:
            return nid
        seen.add(nid)
        cls = node.get("class_type")
        nxt = [v for n, v in _inputs(node).items()
               if is_link(v) and _is_latent_input(info, cls, n)]
        link = nxt[0] if nxt else None
    return None


def sampler_chain(workflow: dict, info: Optional[dict] = None) -> list:
    """Sampler node ids in run order: the head is the first sampler (in workflow
    order) with no sampler upstream on its latent path, then each sampler whose
    latent comes from the previous one, through non-sampler latent nodes such as
    a latent upscale. Independent of dict order within a chain. ``[]`` when the
    workflow has no sampler."""
    samplers = [str(nid) for nid, node in workflow.items()
                if isinstance(node, dict) and node.get("class_type") in SAMPLER_CLASSES]
    if not samplers:
        return []
    upstream = {sid: _upstream_sampler(workflow, sid, info) for sid in samplers}
    heads = [sid for sid in samplers if upstream[sid] is None]
    chain = [heads[0] if heads else samplers[0]]
    while True:
        nxt = [sid for sid in samplers if upstream[sid] == chain[-1] and sid not in chain]
        if not nxt:
            return chain
        chain.append(nxt[0])


def output_nodes(workflow: dict, info: Optional[dict]) -> list:
    """Node ids ComfyUI runs as outputs: ``output_node`` per *info*, else a
    save/preview class by name."""
    out = []
    for nid, node in workflow.items():
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type") or ""
        spec = info.get(cls) if isinstance(info, dict) else None
        if isinstance(spec, dict) and "output_node" in spec:
            if spec.get("output_node") is True:
                out.append(str(nid))
        elif cls in _OUTPUT_CLASSES or cls.startswith(("Save", "Preview")):
            out.append(str(nid))
    return out


def reachable(workflow: dict, info: Optional[dict]) -> set:
    """Node ids an output node depends on (ComfyUI validates and runs only these).
    Every node id when the workflow has no known output node."""
    outs = output_nodes(workflow, info)
    if not outs:
        return {str(nid) for nid in workflow}
    seen: set = set()
    stack = list(outs)
    while stack:
        nid = stack.pop()
        if nid in seen or not isinstance(workflow.get(nid), dict):
            continue
        seen.add(nid)
        stack.extend(str(v[0]) for v in _inputs(workflow[nid]).values() if is_link(v))
    return seen


def looks_like_model_files(options: list, current: Optional[str] = None) -> bool:
    """True when a combo's options look like model files (a mismatch is then a
    missing-model error we can name), not an enum like sampler_name / scheduler.

    With 2+ live options this is decided from *options* ALONE: a real enum
    (sampler_name, scheduler, ...) always has several live choices, and none
    of them can ever look like a filename, so blending an unrelated *current*
    value into that vote could only ever wrongly flip a genuine enum.

    With 0 or 1 live options there is not enough of a sample to judge alone:
    that is exactly what "ComfyUI has NOTHING of this file type installed"
    (an empty list) or "this loader's only live choice is a non-file
    sentinel" (e.g. a VAE loader offering just its built-in pixel-space
    passthrough when no external VAE is installed) looks like. There *current*
    - the node's value already in the workflow JSON, a concrete filename
    regardless of whether ComfyUI has it installed - is the fallback signal,
    so the slot still surfaces as "install this" instead of silently
    vanishing from the picker (and from preflight_models(), which walks the
    same slots). A single-option enum whose lone value is itself a stray
    extension-like string is the residual false-positive this cannot rule
    out; this validation is best-effort."""
    opts = options or []
    if len(opts) > 1:
        hits = sum(1 for o in opts if o.lower().endswith(MODEL_FILE_EXTS))
        return hits >= max(1, len(opts) // 2)
    if opts and opts[0].lower().endswith(MODEL_FILE_EXTS):
        return True
    return bool(current) and current.lower().endswith(MODEL_FILE_EXTS)


# ---------------------------------------------------------------------------
#  Media loaders and widget inputs
# ---------------------------------------------------------------------------

# Loader class -> (kind, the input that names the file in ComfyUI's input folder).
MEDIA_LOADERS: dict[str, tuple[str, str]] = {
    "LoadImage": ("image", "image"),
    "LoadImageMask": ("image", "image"),
    "LoadImageOutput": ("image", "image"),
    "LoadAudio": ("audio", "audio"),
    "LoadVideo": ("video", "file"),
}

# File names ComfyUI ships as samples; a loader left on one is unfilled.
PLACEHOLDER_FILES = frozenset({"example.png"})

# Image roles a page offers as standard fields.
IMAGE_ROLES = ("start_image", "end_image")

# Keys that name the workflow's only loader of one kind.
KIND_KEYS = {"reference_audio": "audio", "input_video": "video"}

# Nodes with an optional start/end image input, used when /object_info is absent.
ROLE_INPUT_NODES: dict[str, tuple[str, ...]] = {
    "WanImageToVideo": ("start_image",),
    "WanFunControlToVideo": ("start_image",),
    "WanFirstLastFrameToVideo": ("start_image", "end_image"),
    "WanFunInpaintToVideo": ("start_image", "end_image"),
    "WanCameraImageToVideo": ("start_image",),
    "Wan22ImageToVideoLatent": ("start_image",),
    "WanInfiniteTalkToVideo": ("start_image",),
}

MAX_WORKFLOW_FIELDS = 64
MAX_MEDIA_FILES = 8

# Input names that can name a location; never settable through workflow fields.
_PATHLIKE_PARTS = ("path", "file", "dir", "folder", "url", "uri", "prefix", "location")

# Spec flags of an input whose choices are files in ComfyUI's input folder.
_UPLOAD_KEYS = ("image_upload", "video_upload", "audio_upload", "upload", "remote")


class MediaInputError(ValueError):
    """A media input key or file that cannot be bound to the workflow."""


class MissingMediaInputs(MediaInputError):
    """Loaders the run needs that have no file. ``titles`` names each one."""

    def __init__(self, titles: list):
        self.titles = list(titles)
        super().__init__(
            "This workflow needs a file for: " + ", ".join(self.titles)
            + ". Give one in the field of that name on the media page, as "
            "\"images\" in the API request, or with --input on the command line.")


# Upper bounds a non-owner may set on a workflow field, by what the input sizes,
# per media; the same bounds as the request's own options. A workflow's own larger
# value stays settable.
NON_OWNER_CAPS = {
    "image": {"size": 2048, "frames": 1201, "batch": 16, "steps": 200, "duration": 20.0,
              "fps": 60},
    "video": {"size": 4096, "frames": 1201, "batch": 1, "steps": 200, "duration": 20.0,
              "fps": 60},
    "music": {"size": 4096, "frames": 1201, "batch": 1, "steps": 200, "duration": 3600.0,
              "fps": 60},
}
_CAP_NAMES = {
    "size": {"width", "height"},
    "frames": {"length", "frames", "num_frames", "frame_count", "video_frames", "max_frames",
               "frame_load_cap"},
    "batch": {"batch_size", "batch_count", "batch", "amount"},
    "steps": {"steps", "num_steps", "total_steps", "num_inference_steps"},
    "duration": {"seconds", "duration", "duration_seconds", "audio_duration"},
    "fps": {"fps", "frame_rate"},
}
# Number inputs a non-owner may set within ComfyUI's own range: they choose how
# the job samples, not how much work it is.
_NON_OWNER_NUMBERS = frozenset({
    "seed", "noise_seed", "cfg", "denoise", "shift", "max_shift", "base_shift", "guidance",
    "strength", "strength_model", "strength_clip", "lyrics_strength", "start_at_step",
    "end_at_step", "bpm",
})
# Choice inputs a non-owner may set.
_NON_OWNER_CHOICES = frozenset({
    "sampler_name", "scheduler", "add_noise", "return_with_leftover_noise", "keyscale",
    "timesignature", "language",
})


def _cap_kind(input_name: str) -> Optional[str]:
    return next((kind for kind, names in _CAP_NAMES.items() if input_name in names), None)


def non_owner_field(field: dict, media: str) -> Optional[dict]:
    """*field* as a non-owner may set it, or None when only the owner may.

    A non-owner may set: a number input that sizes the job (``width``, ``height``,
    a frame count, a batch, steps, a duration, a frame rate), with its ``max``
    lowered to :data:`NON_OWNER_CAPS` for *media* (never below the workflow's own
    current value); a number input of ``_NON_OWNER_NUMBERS`` within ComfyUI's
    range (``denoise`` at most 1); a choice of ``_NON_OWNER_CHOICES``; and the
    prompt text of a text encoder. Every other input, a true/false input, and any
    sizing input for an unknown *media* are the owner's."""
    t, name = field["type"], field["input_name"]
    if t == "STRING":
        return field if field.get("prompt_text") else None
    if t == "COMBO":
        return field if name in _NON_OWNER_CHOICES else None
    if t not in ("INT", "FLOAT"):
        return None
    if name in _NON_OWNER_NUMBERS:
        if name == "denoise" and field.get("max", 1.0) > 1.0:
            return {**field, "max": 1.0}
        return field
    caps = NON_OWNER_CAPS.get(media)
    kind = _cap_kind(name)
    if caps is None or kind is None:
        return None
    current = field.get("current")
    limit = caps[kind]
    if isinstance(current, (int, float)) and not isinstance(current, bool):
        limit = max(limit, current)
    if "max" in field and field["max"] <= limit:
        return field
    return {**field, "max": limit}


class WorkflowInputError(ValueError):
    """A workflow field value that is refused. The message names the field."""


def node_title(workflow: dict, node_id: str) -> str:
    """A node's title from the workflow (``_meta.title``), else its class."""
    node = workflow.get(str(node_id))
    meta = node.get("_meta") if isinstance(node, dict) else None
    title = meta.get("title") if isinstance(meta, dict) else None
    if isinstance(title, str) and title.strip():
        return title.strip()
    return str(node.get("class_type")) if isinstance(node, dict) else str(node_id)


def _consumers(workflow: dict, node_id: str) -> list:
    out = []
    for nid, node in workflow.items():
        for name, v in _inputs(node).items():
            if is_link(v) and str(v[0]) == node_id:
                out.append({"node_id": str(nid), "title": node_title(workflow, str(nid)),
                            "input_name": name})
    return out


def _downstream_role(workflow: dict, node_id: str) -> Optional[str]:
    """The first of ``IMAGE_ROLES`` that the output of *node_id* reaches, directly or
    through other nodes (a resize, a crop), within 8 hops; None otherwise."""
    frontier, seen = [node_id], {node_id}
    for _ in range(8):
        nxt = []
        for nid in frontier:
            for c in _consumers(workflow, nid):
                if c["input_name"] in IMAGE_ROLES:
                    return c["input_name"]
                if c["node_id"] not in seen and workflow.get(c["node_id"], {}).get(
                        "class_type") not in SAMPLER_CLASSES:
                    seen.add(c["node_id"])
                    nxt.append(c["node_id"])
        frontier = nxt
        if not frontier:
            break
    return None


def _loader_filled(node: dict, info: Optional[dict]) -> bool:
    entry = MEDIA_LOADERS.get(str(node.get("class_type")))
    if entry is None:
        return True
    cls, name = node.get("class_type"), entry[1]
    current = _inputs(node).get(name)
    if not isinstance(current, str) or not current.strip():
        return False
    plain = current.rsplit(" [", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
    if plain in PLACEHOLDER_FILES:
        return False
    spec = info.get(cls) if isinstance(info, dict) else None
    options = combo_options(spec, name) if isinstance(spec, dict) else None
    if options and cls != "LoadImageOutput":
        return current in options or current.rsplit(" [", 1)[0] in options
    return True


def media_inputs(workflow: dict, info: Optional[dict], reach: Optional[set] = None) -> list:
    """Every media loader of *workflow*: ``{node_id, class_type, kind, input_name,
    title, feeds, role, current, filled, required}``. ``feeds`` lists the inputs
    it is linked to; ``role`` is ``start_image``/``end_image`` when it feeds one;
    ``filled`` is False on a placeholder or a file ComfyUI does not list;
    ``required`` is True when an output node depends on it."""
    reach = reachable(workflow, info) if reach is None else reach
    out = []
    for nid, node in workflow.items():
        cls = node.get("class_type") if isinstance(node, dict) else None
        if cls not in MEDIA_LOADERS:
            continue
        nid = str(nid)
        kind, name = MEDIA_LOADERS[cls]
        feeds = _consumers(workflow, nid)
        role = _downstream_role(workflow, nid)
        out.append({"node_id": nid, "class_type": cls, "kind": kind, "input_name": name,
                    "title": node_title(workflow, nid), "feeds": feeds, "role": role,
                    "current": _inputs(node).get(name),
                    "filled": _loader_filled(node, info), "required": nid in reach})
    return out


def img2img_loader(workflow: dict, info: Optional[dict]) -> Optional[str]:
    """The workflow's own image loader an img2img source goes to: the one feeding a
    VAE encode, else the only image loader an output depends on, else None."""
    loaders = [m for m in media_inputs(workflow, info)
               if m["kind"] == "image" and m["required"]]
    encoding = [m for m in loaders
                if any(workflow.get(f["node_id"], {}).get("class_type", "").startswith("VAEEncode")
                       for f in m["feeds"])]
    if len(encoding) == 1:
        return encoding[0]["node_id"]
    if len(loaders) == 1:
        return loaders[0]["node_id"]
    return None


def _has_role_input(node: dict, role: str, info: Optional[dict]) -> bool:
    cls = node.get("class_type")
    if input_type(info, cls, role) == "IMAGE":
        return True
    return role in ROLE_INPUT_NODES.get(str(cls), ())


def role_slots(workflow: dict, info: Optional[dict]) -> dict:
    """``{role: node_id}`` for each of ``IMAGE_ROLES`` that a node upstream of the
    head sampler takes as an input not yet linked, the head's latent source
    first. A new loader can be linked there."""
    chain = sampler_chain(workflow, info)
    if not chain:
        return {}
    head = chain[0]
    order: list = []
    latent = link_source_id(workflow[head], "latent_image")
    if latent is not None:
        order.append(latent)
    seen, stack = set(), [head]
    while stack:
        nid = stack.pop(0)
        if nid in seen or not isinstance(workflow.get(nid), dict):
            continue
        seen.add(nid)
        if nid != head and nid not in order:
            order.append(nid)
        stack.extend(str(v[0]) for v in _inputs(workflow[nid]).values() if is_link(v))
    slots: dict = {}
    for role in IMAGE_ROLES:
        for nid in order:
            node = workflow.get(nid)
            if (isinstance(node, dict) and _has_role_input(node, role, info)
                    and not is_link(_inputs(node).get(role))):
                slots[role] = nid
                break
    return slots


def bind_media_inputs(workflow: dict, files: dict, info: Optional[dict]) -> list:
    """Decide where each given file goes, without writing anything.

    *files* maps a key to a path: a loader's node id, a loader's title (any case),
    a role (``start_image``/``end_image``) or a ``KIND_KEYS`` key for the only
    loader of that kind. A role goes to the loader feeding it,
    else to a node taking that role as an unlinked input (:func:`role_slots`),
    where a new LoadImage is linked. Returns ``[{"key", "path", "kind", "node_id",
    "input_name", "title", "new_loader"}]``; ``new_loader`` entries have
    ``node_id`` = the node to link and ``input_name`` = the role.

    Raises :class:`MediaInputError` for more than ``MAX_MEDIA_FILES`` files, an
    unknown or ambiguous key, or two keys naming one loader, and
    :class:`MissingMediaInputs` for every loader an output needs that has no file
    and is not filled."""
    files = dict(files or {})
    if len(files) > MAX_MEDIA_FILES:
        raise MediaInputError(f"At most {MAX_MEDIA_FILES} input files per request.")
    loaders = media_inputs(workflow, info)
    by_id = {m["node_id"]: m for m in loaders}
    slots = role_slots(workflow, info)
    bindings: list = []
    used: set = set()
    for key, path in files.items():
        k = str(key).strip()
        match = None
        if k in by_id:
            match = by_id[k]
        else:
            titled = [m for m in loaders if m["title"].lower() == k.lower()]
            if len(titled) > 1:
                raise MediaInputError(f"More than one input is titled \"{k}\"; use its node id.")
            if titled:
                match = titled[0]
            elif k in KIND_KEYS:
                of_kind = [m for m in loaders if m["kind"] == KIND_KEYS[k] and m["required"]]
                if len(of_kind) != 1:
                    label = k.replace("_", " ")
                    raise MediaInputError(
                        f"This workflow has {len(of_kind) or 'no'} {KIND_KEYS[k]} inputs for "
                        f"the {label}; " + ("use a loader's title or node id."
                                            if of_kind else "use a workflow that has one."))
                match = of_kind[0]
            elif k in IMAGE_ROLES:
                feeding = [m for m in loaders if m["role"] == k]
                if len(feeding) > 1:
                    raise MediaInputError(f"More than one image input feeds {k}; use a node id.")
                match = feeding[0] if feeding else None
                if match is None:
                    if k not in slots:
                        label = k.replace("_", " ")
                        raise MediaInputError(f"This workflow has no {label} input.")
                    if ("role", k) in used:
                        raise MediaInputError(f"Two files were given for {k}.")
                    used.add(("role", k))
                    bindings.append({"key": k, "path": path, "kind": "image",
                                     "node_id": slots[k], "input_name": k,
                                     "title": k.replace("_", " ").capitalize(),
                                     "new_loader": True})
                    continue
            else:
                raise MediaInputError(f"This workflow has no input named \"{k}\".")
        if match["node_id"] in used:
            raise MediaInputError(f"Two files were given for \"{match['title']}\".")
        used.add(match["node_id"])
        bindings.append({"key": k, "path": path, "kind": match["kind"],
                         "node_id": match["node_id"], "input_name": match["input_name"],
                         "title": match["title"], "new_loader": False})
    missing = [m["title"] for m in loaders
               if m["required"] and not m["filled"] and m["node_id"] not in used]
    if missing:
        raise MissingMediaInputs(missing)
    return bindings


def _next_id(workflow: dict) -> str:
    nums = [int(k) for k in workflow if str(k).isdigit()]
    n = (max(nums) + 1) if nums else 1
    while str(n) in workflow:
        n += 1
    return str(n)


def apply_media_bindings(workflow: dict, bindings: list, uploaded: dict) -> None:
    """Write each binding's uploaded file name (``uploaded[key]``) into its
    loader, or add a LoadImage holding it and link it to the binding's node and
    role input. Writes the workflow in place."""
    for b in bindings:
        name = uploaded[b["key"]]
        if b["new_loader"]:
            nid = _next_id(workflow)
            workflow[nid] = {"class_type": "LoadImage",
                             "inputs": {"image": name, "upload": "image"},
                             "_meta": {"title": b["title"]}}
            workflow[b["node_id"]].setdefault("inputs", {})[b["input_name"]] = [nid, 0]
        else:
            workflow[b["node_id"]]["inputs"][b["input_name"]] = name


def _widget_spec(entry: list) -> dict:
    meta = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
    spec = {}
    for k in ("min", "max", "step"):
        if isinstance(meta.get(k), (int, float)) and not isinstance(meta.get(k), bool):
            spec[k] = meta[k]
    if meta.get("multiline") is True:
        spec["multiline"] = True
    return spec


def _is_pathlike(name: str) -> bool:
    low = name.lower()
    return any(part in low for part in _PATHLIKE_PARTS)


def page_prompt_keys(workflow: dict, info: Optional[dict]) -> set:
    """``node_id.input`` keys the page's prompt and negative prompt write to: the
    text fields traced back from the head sampler of the chain."""
    chain = sampler_chain(workflow, info)
    if not chain:
        return set()
    pos, neg = sampler_text_nodes(workflow, chain[0], info)
    return {f"{nid}.{name}" for nid, name in prompt_targets(workflow, pos + neg, info)}


def widget_inputs(workflow: dict, info: Optional[dict], reach: Optional[set] = None) -> list:
    """Every literal input of a node an output depends on that the user may set:
    ``{key, node_id, title, class_type, input_name, type, current, options?, min?,
    max?, step?, multiline?}``. Leaves out links, media loader files, model-file
    combos, path-like inputs and the text fields the page's prompt and negative
    prompt write to. ``[]`` without *info*."""
    if not isinstance(info, dict):
        return []
    reach = reachable(workflow, info) if reach is None else reach
    prompt_keys = page_prompt_keys(workflow, info)
    out = []
    for nid, node in workflow.items():
        nid = str(nid)
        cls = node.get("class_type") if isinstance(node, dict) else None
        if nid not in reach or cls not in info:
            continue
        for name, value in _inputs(node).items():
            if is_link(value) or _is_pathlike(name) or f"{nid}.{name}" in prompt_keys:
                continue
            if cls in MEDIA_LOADERS and name in (MEDIA_LOADERS[cls][1], "upload"):
                continue
            entry = input_spec(info, cls, name)
            t = input_type(info, cls, name)
            if entry is None or t not in ("INT", "FLOAT", "BOOLEAN", "STRING", "COMBO"):
                continue
            field = {"key": f"{nid}.{name}", "node_id": nid, "title": node_title(workflow, nid),
                     "class_type": cls, "input_name": name, "type": t, "current": value}
            meta = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
            if any(k in meta for k in _UPLOAD_KEYS):
                continue
            if t == "COMBO":
                options = combo_options(info[cls], name) or []
                if looks_like_model_files(options, current=value if isinstance(value, str) else None):
                    continue
                field["options"] = options
            field.update(_widget_spec(entry))
            if t == "STRING":
                field["prompt_text"] = name in text_fields(node, info) and (
                    cls in PROMPT_FIELDS or cls in NAMED_TEXT_FIELDS)
            out.append(field)
    return out


def _check_value(field: dict, value, owner: bool):
    t = field["type"]
    if t == "BOOLEAN":
        if not isinstance(value, bool):
            raise ValueError("must be true or false")
        return value
    if t in ("INT", "FLOAT"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a number")
        if t == "INT":
            if isinstance(value, float):
                if not value.is_integer():
                    raise ValueError("must be a whole number")
                value = int(value)
        elif value != value or value in (float("inf"), float("-inf")):
            raise ValueError("must be a finite number")
        if "min" in field and value < field["min"]:
            raise ValueError(f"must be at least {field['min']}")
        if "max" in field and value > field["max"]:
            raise ValueError(f"must be at most {field['max']}")
        return value
    if t == "COMBO":
        if value not in field.get("options", []):
            raise ValueError("is not one of the choices")
        return value
    if t == "STRING":
        if not isinstance(value, str):
            raise ValueError("must be text")
        if not owner and not field.get("prompt_text"):
            raise ValueError("can be set only by the owner")
        return value
    raise ValueError("cannot be set")


def workflow_field_values(workflow: dict, values: Optional[dict]) -> dict:
    """``{(node_id, input_name): value}`` the graph holds now for each field of
    *values* (``{node_id: {input_name: value}}``); for :func:`overridden_fields`."""
    out: dict = {}
    for nid, inputs in (values or {}).items():
        node = workflow.get(str(nid))
        if isinstance(node, dict) and isinstance(inputs, dict):
            for name in inputs:
                out[(str(nid), name)] = _inputs(node).get(name)
    return out


def overridden_fields(workflow: dict, written: dict) -> list:
    """One note per field of *written* (from :func:`workflow_field_values` right
    after :func:`apply_workflow_inputs`) whose value the request's own options
    have since replaced."""
    notes = []
    for (nid, name), value in written.items():
        now = _inputs(workflow.get(nid)).get(name)
        if now != value:
            notes.append(f"The workflow field {node_title(workflow, nid)}.{name} was replaced "
                         f"by this request's own setting ({now!r}); change that setting "
                         "instead.")
    return notes


def apply_workflow_inputs(workflow: dict, values: Optional[dict], info: Optional[dict], *,
                          owner: bool, media: str = "") -> int:
    """Validate ``{node_id: {input_name: value}}`` against :func:`widget_inputs`
    and write every value, or raise :class:`WorkflowInputError` naming the first
    bad field and write nothing. More than ``MAX_WORKFLOW_FIELDS`` fields, a field
    that is not a settable widget (a link, a media file, a model file, a path-like
    input, an unknown node or input), a wrong type, an out-of-range number, a
    choice not offered, and for a non-owner any field :func:`non_owner_field`
    leaves to the owner or a value past its bound for *media* are refused.
    Returns the number of fields written."""
    if not values:
        return 0
    if not isinstance(values, dict) or not all(isinstance(v, dict) for v in values.values()):
        raise WorkflowInputError("Workflow fields must be {node id: {input: value}}.")
    count = sum(len(v) for v in values.values())
    if count > MAX_WORKFLOW_FIELDS:
        raise WorkflowInputError(f"At most {MAX_WORKFLOW_FIELDS} workflow fields per request.")
    if not isinstance(info, dict):
        raise WorkflowInputError(
            "Workflow fields cannot be checked: ComfyUI's node list could not be read.")
    fields = {f["key"]: f for f in widget_inputs(workflow, info)}
    prompt_keys = page_prompt_keys(workflow, info)
    writes = []
    for nid, inputs in values.items():
        for name, value in inputs.items():
            key = f"{nid}.{name}"
            label = (f"{node_title(workflow, str(nid))}.{name}"
                     if isinstance(workflow.get(str(nid)), dict) else key)
            field = fields.get(key)
            if field is None and key in prompt_keys:
                raise WorkflowInputError(
                    f"{label} is the workflow's prompt; set it with the prompt or "
                    "negative prompt.")
            if field is None:
                raise WorkflowInputError(f"{label} cannot be set from localm.")
            if not owner:
                field = non_owner_field(field, media)
                if field is None:
                    raise WorkflowInputError(f"{label} can be set only by the owner.")
            try:
                writes.append((str(nid), name, _check_value(field, value, owner)))
            except ValueError as e:
                raise WorkflowInputError(f"{label} {e}.") from None
    for nid, name, value in writes:
        workflow[nid]["inputs"][name] = value
    return len(writes)


# ---------------------------------------------------------------------------
#  Writes shared by the image, music and video builders
# ---------------------------------------------------------------------------

# KSamplerAdvanced's end_at_step default; a value at or above it means "to the end".
STEP_SENTINEL = 10000

NO_PROMPT_WARNING = ("This workflow has no text prompt input localm can reach from "
                     "its sampler, so the prompt was not used.")
NO_NEGATIVE_WARNING = ("This workflow has no negative prompt input localm can reach from "
                       "its sampler, so the negative prompt was not used.")


def write_prompt(workflow: dict, node_ids: list, text: str, info: Optional[dict]) -> int:
    """Write *text* to every :func:`prompt_targets` field of *node_ids*. Returns
    the number of fields written."""
    targets = prompt_targets(workflow, node_ids, info)
    for nid, field in targets:
        workflow[nid]["inputs"][field] = text
    return len(targets)


def prompt_spread_note(workflow: dict, node_ids: list, info: Optional[dict],
                       which: str) -> Optional[str]:
    """A note naming the text nodes after the first that :func:`write_prompt`
    writes *which* ("prompt", "negative prompt") to, or None when it reaches one
    node or none."""
    seen: list = []
    for nid, _field in prompt_targets(workflow, node_ids, info):
        if nid not in seen:
            seen.append(nid)
    if len(seen) < 2:
        return None
    names = ", ".join(f'"{node_title(workflow, nid)}"' for nid in seen[1:])
    return (f"The {which} also went to {names}, which feed the same sampler "
            f"through a combine or concat node.")


def _scale_step(value, old: int, steps: int):
    if not isinstance(value, int) or isinstance(value, bool):
        return value
    if value >= STEP_SENTINEL:
        return value
    if value >= old:
        return steps
    if value <= 0:
        return 0
    return min(max(int(value * steps / old + 0.5), 1), max(1, steps - 1))


def set_chain_steps(workflow: dict, chain: list, steps: int) -> None:
    """Set *steps* on every sampler of *chain* that has a ``steps`` input, and
    rescale each KSamplerAdvanced ``start_at_step``/``end_at_step`` split in
    proportion: an end at or past the old step count becomes *steps*, an end at
    ``STEP_SENTINEL`` or above is kept, an inner hand-over step maps to the same
    value for the stage that ends there and the stage that starts there and stays
    within 1..steps-1. ``add_noise`` and ``return_with_leftover_noise`` are not
    touched."""
    handover: dict = {}
    for sid in chain:
        inputs = _inputs(workflow.get(sid))
        if "steps" not in inputs:
            continue
        old = inputs["steps"]
        inputs["steps"] = steps
        if not (isinstance(old, int) and not isinstance(old, bool) and old > 0):
            continue
        for key in ("start_at_step", "end_at_step"):
            if key not in inputs:
                continue
            orig = inputs[key]
            if key == "start_at_step" and orig in handover:
                inputs[key] = handover[orig]
                continue
            inputs[key] = _scale_step(orig, old, steps)
            if key == "end_at_step":
                handover[orig] = inputs[key]


def empty_stages(workflow: dict, chain: list) -> list:
    """Sampler ids of *chain* whose ``start_at_step`` is at or past its
    ``end_at_step`` (below ``STEP_SENTINEL``): stages that run no step."""
    out = []
    for sid in chain:
        inputs = _inputs(workflow.get(sid))
        start, end = inputs.get("start_at_step"), inputs.get("end_at_step")
        if (isinstance(start, int) and isinstance(end, int) and end < STEP_SENTINEL
                and start >= end):
            out.append(sid)
    return out


LORA_STAGES = ("both", "high", "low")
_LORA_NODE = "LoraLoaderModelOnly"


def model_roots(workflow: dict, chain: list) -> list:
    """``[(node_id, slot)]``, in chain order and distinct: for each sampler of
    *chain*, the output at the root of its model link (followed through
    ``model`` inputs, or a guider's): the diffusion model loader it samples."""
    out: list = []
    for sid in chain:
        node = workflow.get(sid)
        link = _inputs(node).get("model", _inputs(node).get("guider"))
        seen: set = set()
        root = None
        for _ in range(_MAX_HOPS):
            if not is_link(link):
                break
            nid = str(link[0])
            src = workflow.get(nid)
            if not isinstance(src, dict) or nid in seen:
                break
            seen.add(nid)
            root = (nid, link[1])
            link = _inputs(src).get("model")
        if root is not None and root not in out:
            out.append(root)
    return out


def insert_loras(workflow: dict, chain: list, loras: list, info: Optional[dict]) -> list:
    """Insert one ``LoraLoaderModelOnly`` per LoRA and stage right after the
    diffusion model loader it applies to, rerouting that loader's consumers.
    *loras* is ``[{"name", "file", "strength", "stage"}]``: ``file`` the name
    ComfyUI lists, ``stage`` one of :data:`LORA_STAGES`; with two or more model
    loaders in the chain (:func:`model_roots`) ``high`` is the first sampler's
    and ``low`` the last sampler's, ``both`` every one. Returns the new node ids.
    Raises :class:`WorkflowInputError` when ComfyUI has no such node or does not
    list a file, a strength is not a finite number, the chain has no model loader,
    or a stage names a model a one-model chain does not have."""
    if not loras:
        return []
    options = combo_options((info or {}).get(_LORA_NODE), "lora_name")
    if options is None:
        raise WorkflowInputError(
            f"ComfyUI's node list has no {_LORA_NODE}, so a LoRA cannot be added; "
            "update ComfyUI.")
    roots = model_roots(workflow, chain)
    if not roots:
        raise WorkflowInputError("This workflow has no diffusion model loader feeding its "
                                 "sampler, so a LoRA cannot be added.")
    current = {root: root for root in roots}
    added: list = []
    for lora in loras:
        name, stage = lora["name"], lora.get("stage") or "both"
        if stage not in LORA_STAGES:
            raise WorkflowInputError(f"LoRA {name}: the stage must be one of "
                                     + ", ".join(LORA_STAGES) + ".")
        strength = lora.get("strength")
        if (isinstance(strength, bool) or not isinstance(strength, (int, float))
                or strength != strength or strength in (float("inf"), float("-inf"))):
            raise WorkflowInputError(f"LoRA {name}: the strength must be a finite number.")
        if lora["file"] not in options:
            raise WorkflowInputError(
                f"ComfyUI does not list the LoRA file {lora['file']} ({name}); put it in "
                "ComfyUI's loras folder, or register it in localm for the managed ComfyUI.")
        if stage == "both":
            targets = roots
        elif len(roots) < 2:
            raise WorkflowInputError(
                f"LoRA {name}: this workflow has one diffusion model, so it has no "
                f"{stage}-noise stage; use the stage both.")
        else:
            targets = [roots[0] if stage == "high" else roots[-1]]
        for root in targets:
            src = current[root]
            nid = _next_id(workflow)
            for node in workflow.values():
                for key, val in _inputs(node).items():
                    if is_link(val) and str(val[0]) == src[0] and val[1] == src[1]:
                        node["inputs"][key] = [nid, 0]
            workflow[nid] = {"class_type": _LORA_NODE,
                             "inputs": {"model": [src[0], src[1]], "lora_name": lora["file"],
                                        "strength_model": float(lora["strength"])},
                             "_meta": {"title": f"LoRA {name}"}}
            current[root] = (nid, 0)
            added.append(nid)
    return added


def set_chain_value(workflow: dict, chain: list, name: str, value) -> int:
    """Set input *name* to *value* on every sampler of *chain* that has it.
    Returns how many were set."""
    n = 0
    for sid in chain:
        inputs = _inputs(workflow.get(sid))
        if name in inputs and not is_link(inputs[name]):
            inputs[name] = value
            n += 1
    return n


class PreparedInputs:
    """What a builder decided and the caller still has to do: ``bindings`` to
    upload (:func:`bind_media_inputs`), ``warnings`` to show and ``fields``
    (``{"node_id.input": value}``, each workflow field as the graph holds it after
    the call's own values were written) to record."""

    def __init__(self, bindings: Optional[list] = None, warnings: Optional[list] = None,
                 fields: Optional[dict] = None):
        self.bindings = list(bindings or [])
        self.warnings = list(warnings or [])
        self.fields = dict(fields or {})

    def record(self) -> dict:
        """``{"input_files": {key: path}, "workflow_inputs": {"node.input": value}}``
        for a sidecar, each left out when empty."""
        out: dict = {}
        files = {str(b["key"]): str(b["path"]) for b in self.bindings}
        if files:
            out["input_files"] = files
        if self.fields:
            out["workflow_inputs"] = dict(self.fields)
        return out


def sent_fields(workflow: dict, values: Optional[dict]) -> dict:
    """``{"node_id.input": value}`` the graph holds for each field of *values*."""
    return {f"{nid}.{name}": v for (nid, name), v in workflow_field_values(workflow, values).items()}


def upload_bindings(workflow: dict, prepared: Optional[PreparedInputs], upload, record) -> tuple[bool, str]:
    """Upload each bound file with ``upload(path, kind) -> name``, pass each name to
    ``record(name)`` as soon as it is uploaded, then write the names into the
    workflow (:func:`apply_media_bindings`). Returns ``(ok, message)``; a failed
    upload names the input and stops."""
    bindings = prepared.bindings if prepared is not None else []
    uploaded: dict = {}
    for b in bindings:
        try:
            name = upload(b["path"], b["kind"])
        except Exception as e:
            return False, f"Failed to upload {b['title']} to ComfyUI: {e}"
        record(name)
        uploaded[b["key"]] = name
    apply_media_bindings(workflow, bindings, uploaded)
    return True, ""


def describe_inputs(workflow: dict, info, shown: list, *, owner: bool,
                    media: str = "") -> dict:
    """The page's view of *workflow*: ``media_inputs`` (each loader with its title,
    kind, role, what it feeds, whether it is filled and required; never ComfyUI's
    input folder listing), ``roles`` (``{start_image, end_image}`` -> whether the
    workflow can take that image; None when none was found and ComfyUI's node list
    could not be read, so it cannot be told), ``fields`` (settable inputs, or None when
    ComfyUI's node list could not be read; a field :func:`non_owner_field` leaves
    to the owner is marked ``owner_only`` and left out for a non-owner, whose
    fields carry their non-owner bounds), ``shown`` (saved keys that
    still exist) and, for *media* "image", ``img2img_loader`` (the loader an
    img2img source goes to, or None)."""
    reach = reachable(workflow, info)
    loaders = []
    for m in media_inputs(workflow, info, reach):
        loaders.append({k: m[k] for k in ("node_id", "class_type", "kind", "title", "role",
                                          "feeds", "filled", "required")})
    slots = role_slots(workflow, info)
    # Without ComfyUI's node list a role that was not found may still exist.
    unfound = None if info is None else False
    roles = {r: True if r in slots or any(m["role"] == r for m in loaders) else unfound
             for r in IMAGE_ROLES}
    fields = None
    if info is not None:
        fields = []
        for f in widget_inputs(workflow, info, reach):
            guest = non_owner_field(f, media)
            if guest is None and not owner:
                continue
            shown_field = f if owner or guest is None else guest
            fields.append({**shown_field, "owner_only": guest is None})
    valid = {f["key"] for f in fields} if fields is not None else None
    out = {"media_inputs": loaders, "roles": roles, "fields": fields,
           "shown": [k for k in shown if valid is None or k in valid]}
    if media == "image":
        out["img2img_loader"] = img2img_loader(workflow, info)
    return out
