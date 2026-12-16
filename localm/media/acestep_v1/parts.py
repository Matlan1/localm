# SPDX-License-Identifier: AGPL-3.0-or-later
"""ACE-Step v1 from separate parts: the transformer, the UMT5 text encoder with its
tokenizer, the DCAE autoencoder and the vocoder.

A part is a ``.safetensors`` file, or a folder holding one weights file
(``diffusion_pytorch_model.safetensors`` or ``model.safetensors``), as the upstream
repository ``ACE-Step/ACE-Step-v1-3.5B`` lays them out. Which parts a file holds is read
from the tensor names in its header, bare or under the all-in-one checkpoint's prefixes,
so a file may hold several. The parts of a transformer are taken, for each role, from
the job's slot, else from the transformer's own file, else from the upstream-shaped
folder the transformer sits in, else from the registered models. The UMT5 tokenizer is
the ``tokenizer.json`` of the UMT5 part, or the sentencepiece model its file stores.
"""

from __future__ import annotations

import json
import math
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

ROLES = ("dit", "umt5", "dcae", "vocoder")

LABELS = {"dit": "transformer", "umt5": "UMT5 text encoder", "dcae": "DCAE autoencoder",
          "vocoder": "vocoder", "tokenizer": "UMT5 tokenizer"}

# Native music slot -> the part role it takes for a v1 transformer.
SLOT_ROLES = {"text_encoder": "umt5", "vae": "dcae", "vocoder": "vocoder"}

# Role -> the folder the upstream repository keeps it in.
UPSTREAM_DIRS = {"dit": "ace_step_transformer", "umt5": "umt5-base",
                 "dcae": "music_dcae_f8c8", "vocoder": "music_vocoder"}

# Role -> the tensor-name prefixes it is stored under: bare, or as in the all-in-one file.
PREFIXES = {"dit": ("", "model.diffusion_model."),
            "umt5": ("", "text_encoders.umt5base.transformer."),
            "dcae": ("", "vae.dcae."), "vocoder": ("", "vae.vocoder.")}
SPIECE_KEY = "text_encoders.spiece_model"

WEIGHT_NAMES = ("diffusion_pytorch_model.safetensors", "model.safetensors")
TOKENIZER_NAME = "tokenizer.json"

OFFICIAL_REPO = "ACE-Music/ACE-Step-v1-3.5B"
OFFICIAL_REVISION = "82cd0d7b6322bd28cd4e830fe675ddb6180ce36c"
# Part (``LABELS`` key) -> [(file in OFFICIAL_REPO, bytes, sha256, registry type)] at
# OFFICIAL_REVISION. A pull keeps each in its repository folder.
OFFICIAL_FILES = {
    "dit": [("ace_step_transformer/diffusion_pytorch_model.safetensors", 6611422728,
             "e810f16728d8a2e0d1b9c3a907aac8c9a427ce38edbd890cb3dce5ff92da5aad", "diffusion-unet")],
    "umt5": [("umt5-base/model.safetensors", 1127460248,
              "779cec0d210b2123e21d0a9cd8128f02b4d412627355028965a8be0b241cc3b6", "text-encoder")],
    "tokenizer": [("umt5-base/tokenizer.json", 16837459,
                   "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef", "unknown")],
    "dcae": [("music_dcae_f8c8/diffusion_pytorch_model.safetensors", 313646516,
              "2b0cb469307ac50659d1880db2a99bae47d0df335cbb36853964662d4b80e8ee", "vae")],
    "vocoder": [("music_vocoder/diffusion_pytorch_model.safetensors", 206350988,
                 "c92c9b46e28ab7b37b777780cf4308ad7ddac869636bb77aa61599358c4bc1c0", "vocoder")],
}

_UMT5_WIDTH = 768
_DCAE_AUDIO_CHANNELS = 2


@dataclass(frozen=True)
class Resolved:
    """A v1 transformer and its parts. ``parts`` (the dict ``load_components`` takes) is
    set when every part was found; ``missing`` names the ``LABELS`` keys that were not."""

    transformer: Path
    parts: Optional[dict]
    missing: tuple


_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 512


def weights_file(path) -> Optional[Path]:
    """The ``.safetensors`` file of part *path*: the file itself, or the one weights
    file a folder holds. None when there is none."""
    p = Path(path)
    try:
        if p.is_file():
            return p if p.suffix.lower() == ".safetensors" else None
        if p.is_dir():
            for name in WEIGHT_NAMES:
                if (p / name).is_file():
                    return p / name
    except OSError:
        return None
    return None


def _header(path: Path) -> Optional[dict]:
    """``{tensor name: shape}`` of the safetensors file *path*, cached by path, size and
    modification time; None when it cannot be read."""
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_size, st.st_mtime_ns)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    from .weights import CheckpointFile, names_of
    try:
        with CheckpointFile(path) as handle:
            shapes = {k: handle.shape(k) for k in names_of(handle)}
    except (OSError, ValueError, KeyError, TypeError, struct.error, OverflowError, MemoryError):
        shapes = None
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = shapes
    return shapes


def _is_role(role: str, shapes: dict) -> bool:
    names = shapes.keys()
    if role == "dit":
        return all(any(n.startswith(p) for n in names) for p in ("genre_embedder.", "lyric_embs."))
    if role == "umt5":
        shared = shapes.get("shared.weight")
        return (shared is not None and len(shared) == 2 and shared[1] == _UMT5_WIDTH
                and "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight" in shapes)
    if role == "dcae":
        conv_out = shapes.get("decoder.conv_out.weight")
        return (conv_out is not None and len(conv_out) > 0 and conv_out[0] == _DCAE_AUDIO_CHANNELS
                and "encoder.conv_in.weight" in shapes
                and any(n.startswith("decoder.up_blocks.") for n in names))
    return (any(n.startswith("backbone.stages.") for n in names)
            and any(n.startswith("head.resblocks.") for n in names))


def roles_of_tensors(shapes: dict) -> dict:
    """``{role: prefix}``: the parts (``ROLES``) a file with the tensors *shapes* (name ->
    shape) holds, each with the tensor-name prefix it is stored under."""
    out = {}
    for role, prefixes in PREFIXES.items():
        for prefix in prefixes:
            sub = shapes if not prefix else {k[len(prefix):]: v for k, v in shapes.items()
                                             if k.startswith(prefix)}
            if sub and _is_role(role, sub):
                out[role] = prefix
                break
    return out


def roles_of(path) -> dict:
    """``{role: prefix}`` of the file or folder *path*, read from its weights file's
    header; empty when it holds no v1 part or cannot be read. Never raises."""
    found = weights_file(path)
    if found is None:
        return {}
    shapes = _header(found)
    return {} if shapes is None else roles_of_tensors(shapes)


def has_spiece(path) -> bool:
    """Whether the weights file of *path* stores the UMT5 sentencepiece model."""
    found = weights_file(path)
    shapes = None if found is None else _header(found)
    return bool(shapes) and SPIECE_KEY in shapes


def tokenizer_for(umt5_path) -> Optional[Path]:
    """The tokenizer that goes with the UMT5 part at *umt5_path*: the ``tokenizer.json``
    inside its folder or beside its file, else its weights file when that stores the
    sentencepiece model. None when there is neither."""
    p = Path(umt5_path)
    candidate = (p if p.is_dir() else p.parent) / TOKENIZER_NAME
    if candidate.is_file():
        return candidate
    return weights_file(p) if has_spiece(p) else None


def _upstream_root(transformer: Path) -> Optional[Path]:
    """The folder laid out like the upstream repository that *transformer* (a folder
    or a weights file) belongs to, else None."""
    p = transformer.parent if transformer.is_file() else transformer
    if (p / UPSTREAM_DIRS["dit"]).is_dir():
        return p
    if p.name == UPSTREAM_DIRS["dit"]:
        return p.parent
    return None


def transformer_path(entry) -> Optional[Path]:
    """The v1 transformer that registry *entry* (or a bare ``{"path"}``) names: a file
    or folder holding the transformer, or an upstream-shaped folder holding one. None
    otherwise. Never raises."""
    if not isinstance(entry, dict) or entry.get("model_type") == "lora":
        return None
    raw = _path_of(entry)
    if not raw:
        return None
    from localm.pathsafe import is_unc_or_device_path
    if is_unc_or_device_path(raw):
        return None
    p = Path(raw)
    try:
        if p.suffix.lower() == ".gguf":
            return None
        if p.is_dir() and not roles_of(p) and (p / UPSTREAM_DIRS["dit"]).is_dir():
            p = p / UPSTREAM_DIRS["dit"]
    except OSError:
        return None
    return p if "dit" in roles_of(p) else None


def _path_of(entry) -> str:
    """The stored path of registry *entry*, by the registry's own rule (a malformed entry
    or a path with a ``..`` part gives "")."""
    from localm.media.sdcpp.families import entry_path
    return entry_path(entry) or ""


def entry_for(value: str, reg: dict) -> Optional[dict]:
    """The registry entry *value* names (a registry name or a path), or a bare entry
    for a path that exists; None otherwise."""
    value = (value or "").strip()
    if not value:
        return None
    entry = reg.get(value)
    if isinstance(entry, dict):
        return entry
    try:
        target = Path(value).resolve()
    except (OSError, ValueError):
        return None
    for item in reg.values():
        raw = item.get("path") if isinstance(item, dict) else None
        if isinstance(raw, str) and raw:
            try:
                if Path(raw).resolve() == target:
                    return item
            except (OSError, ValueError):
                continue
    return {"path": str(target)} if target.exists() else None


def slot_part(value: str, role: str, reg: dict) -> Path:
    """The part *value* (a registry name or a path) names for *role*. Raises
    ``ValueError`` saying why when it names no file or a file without that part."""
    entry = entry_for(value, reg)
    if entry is None:
        raise ValueError(f"'{value}' is not a registered model or an existing file.")
    raw = _path_of(entry)
    held = roles_of(raw) if raw else {}
    if role not in held:
        what = (", ".join(f"the ACE-Step v1 {LABELS[r]}" for r in held) if held
                else "no ACE-Step v1 part")
        raise ValueError(f"'{value}' holds {what}, not the ACE-Step v1 {LABELS[role]}.")
    return Path(raw)


def registered_parts(reg: dict, role: str) -> list:
    """``[(name, path)]`` of the registered entries holding the v1 part *role*: by name,
    the files holding that part alone or with some others first, all-in-one checkpoints
    last. GGUF files, LoRAs and network paths are not read."""
    from localm.pathsafe import is_unc_or_device_path
    out = []
    for name, entry in sorted(reg.items()):
        if not isinstance(entry, dict) or entry.get("model_type") == "lora":
            continue
        raw = _path_of(entry)
        if not raw or Path(raw).suffix.lower() == ".gguf" or is_unc_or_device_path(raw):
            continue
        held = roles_of(raw)
        if role in held:
            out.append((len(held) == len(ROLES) and has_spiece(raw), name, Path(raw)))
    return [(name, path) for _whole, name, path in sorted(out)]


def resolve(transformer: Path, slots: dict, reg: dict) -> Resolved:
    """The parts of the v1 *transformer*: for each role the part *slots* names
    (``SLOT_ROLES`` keys; raises ``ValueError`` when one names a file without that
    part), else the transformer's own file, else the upstream-shaped folder the
    transformer sits in, else the first registered entry holding it."""
    found: dict = {}
    for slot, role in SLOT_ROLES.items():
        value = str(slots.get(slot) or "").strip()
        if value:
            found[role] = slot_part(value, role, reg)
    for role in roles_of(transformer):
        found.setdefault(role, transformer)
    root = _upstream_root(transformer)
    if root is not None:
        for role in ROLES:
            candidate = root / UPSTREAM_DIRS[role]
            if role not in found and role in roles_of(candidate):
                found[role] = candidate
    for role in ROLES:
        if role not in found:
            listed = registered_parts(reg, role)
            if listed:
                found[role] = listed[0][1]
    missing = [role for role in ROLES if role not in found]
    tokenizer = tokenizer_for(found["umt5"]) if "umt5" in found else None
    if "umt5" in found and tokenizer is None:
        missing.append("tokenizer")
    if missing:
        return Resolved(transformer, None, tuple(missing))
    files = {role: weights_file(found[role]) for role in ROLES}
    parts: dict[str, Any] = {role: str(files[role]) for role in ROLES}
    parts["prefixes"] = {role: roles_of(files[role])[role] for role in ROLES}
    parts["tokenizer"] = str(tokenizer)
    return Resolved(transformer, parts, ())


def missing_text(missing) -> str:
    """A sentence naming the *missing* parts and where they are looked for."""
    names = ", ".join(LABELS[m] for m in missing)
    where = (" (the tokenizer.json beside the UMT5 text encoder)" if "tokenizer" in missing else "")
    return (f"This ACE-Step v1 transformer needs the {names}{where}: choose it in its slot, keep "
            "it beside the transformer as the upstream folder does, or register it "
            f"(localm add <path>). The official parts are in {OFFICIAL_REPO}.")


def source_key(source) -> str:
    """A hashable, stable form of *source* (a checkpoint path or a part set dict)."""
    return json.dumps(source, sort_keys=True) if isinstance(source, dict) else str(source)


def source_bytes(source) -> int:
    """Bytes the weights of *source* (an all-in-one checkpoint path or a part set dict)
    take as the job holds them, by the same rule as the all-in-one file's size: the
    transformer, DCAE and vocoder as stored, the UMT5 encoder at two bytes per value.
    Reads the headers only."""
    if not isinstance(source, dict):
        return os.path.getsize(source)
    from .weights import CheckpointFile, names_of
    total = 0
    for role in ROLES:
        prefix = source.get("prefixes", {}).get(role, "")
        with CheckpointFile(source[role]) as handle:
            for key in names_of(handle):
                if key.startswith(prefix) and key != SPIECE_KEY:
                    size = 2 if role == "umt5" else _ITEMSIZE.get(handle.dtype_name(key), 2)
                    total += math.prod(handle.shape(key)) * size
    return total


_ITEMSIZE = {"F64": 8, "I64": 8, "U64": 8, "C64": 8, "F32": 4, "I32": 4, "U32": 4,
             "F16": 2, "BF16": 2, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1,
             "F8_E4M3": 1, "F8_E4M3FNUZ": 1, "F8_E5M2": 1, "F8_E5M2FNUZ": 1}


def offer_entries(missing) -> list:
    """The download offers (``native_offer`` source fields) of the official files of the
    *missing* parts (``LABELS`` keys): a missing UMT5 text encoder brings its tokenizer."""
    roles = list(missing)
    if "umt5" in roles and "tokenizer" not in roles:
        roles.append("tokenizer")
    out = []
    for role in roles:
        for file, size, sha256, model_type in OFFICIAL_FILES[role]:
            out.append({"component": role, "file": file, "repo": OFFICIAL_REPO,
                        "spec": f"{OFFICIAL_REPO}@{OFFICIAL_REVISION}:{file}", "name": None,
                        "size_bytes": size, "sha256": sha256, "model_type": model_type})
    return out
