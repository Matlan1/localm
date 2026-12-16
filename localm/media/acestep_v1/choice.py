# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which registered music files the ACE-Step v1 engine runs, and how they are listed.

A file is runnable here when it is an ACE-Step v1 all-in-one checkpoint (the transformer,
the UMT5 text encoder, the DCAE and the vocoder in one ``.safetensors``) or an ACE-Step v1
transformer whose other parts are found (``parts``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from . import parts as v1_parts

ENGINE_ID = "acestep_v1"
PICKER_ENGINE = "acestep-v1"


def checkpoint_path(entry: Optional[dict]) -> Optional[Path]:
    """The file of registry *entry* when it is an ACE-Step v1 all-in-one checkpoint, else None.
    Reads only the file's header (cached by the family classifier). Never raises."""
    from localm.media.sdcpp import families
    if not isinstance(entry, dict) or entry.get("model_type") == "lora":
        return None
    raw = str(entry.get("path") or "")
    if not raw or Path(raw).suffix.lower() != ".safetensors":
        return None
    info = families.music_entry(entry)
    if info is None or info.detail.get("acestep") != "v1" or not info.detail.get("checkpoint"):
        return None
    path = Path(raw)
    return path if path.is_file() else None


def checkpoint_for(value: str, reg: Optional[dict] = None) -> Optional[Path]:
    """The v1 checkpoint file a configured *value* (a registry model name or a file path) names,
    else None."""
    value = (value or "").strip()
    if not value:
        return None
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    entry = reg.get(value)
    if entry is None:
        entry = _entry_for_path(value, reg)
    return checkpoint_path(entry)


def _entry_for_path(value: str, reg: dict) -> Optional[dict]:
    """The registry entry whose file is *value* (a path), else a bare entry for *value*
    when it names an existing file; None otherwise."""
    try:
        target = Path(value).resolve()
    except (OSError, ValueError):
        return None
    for entry in reg.values():
        raw = entry.get("path") if isinstance(entry, dict) else None
        if isinstance(raw, str) and raw and Path(raw).resolve() == target:
            return entry
    return {"path": str(target)} if target.is_file() else None


def listed_checkpoints(reg: dict) -> list:
    """``[{"name", "file", "path"}]``: one row per distinct v1 checkpoint in *reg*. Entries
    that resolve to the same file, or that carry the same file name and size, collapse to
    the first by registry name."""
    seen_paths, seen_sizes, out = set(), set(), []
    for name, entry in sorted(reg.items()):
        path = checkpoint_path(entry)
        if path is None:
            continue
        try:
            real = os.path.normcase(str(path.resolve()))
            size = path.stat().st_size
        except OSError:
            continue
        marker = (path.name.lower(), size)
        if real in seen_paths or marker in seen_sizes:
            continue
        seen_paths.add(real)
        seen_sizes.add(marker)
        out.append({"name": name, "file": path.name, "path": str(path)})
    return out


def transformer_for(value: str, reg: Optional[dict] = None) -> Optional[Path]:
    """The v1 transformer (a part, not an all-in-one checkpoint) a configured *value* (a
    registry model name or a path) names, else None."""
    value = (value or "").strip()
    if not value:
        return None
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    return v1_parts.transformer_path(v1_parts.entry_for(value, reg))


def is_v1(value: str, reg: Optional[dict] = None) -> bool:
    """Whether *value* names an ACE-Step v1 all-in-one checkpoint or a v1 transformer."""
    return checkpoint_for(value, reg) is not None or transformer_for(value, reg) is not None


@dataclass(frozen=True)
class JobSource:
    """What a v1 job loads: ``source`` is the checkpoint path or the part set dict, None
    when parts are ``missing`` (``parts.LABELS`` keys)."""

    source: Union[str, dict, None]
    missing: tuple
    transformer: Optional[Path]


def job_source(blk: dict, reg: Optional[dict] = None) -> Optional[JobSource]:
    """The v1 source the native music block *blk* (``dit`` and the part slots) selects,
    or None when its ``dit`` is no v1 model. Raises ``ValueError`` when a slot names a
    file of another part."""
    if reg is None:
        from localm.config import load_registry
        reg = load_registry()
    dit = str(blk.get("dit") or "")
    checkpoint = checkpoint_for(dit, reg)
    if checkpoint is not None:
        return JobSource(str(checkpoint), (), None)
    transformer = transformer_for(dit, reg)
    if transformer is None:
        return None
    found = v1_parts.resolve(transformer, blk, reg)
    return JobSource(found.parts, found.missing, transformer)


def listed_transformers(reg: dict) -> list:
    """``[{"name", "file", "path"}]``: one row per registered v1 transformer that is no
    all-in-one checkpoint (a part file, a part folder or an upstream-shaped folder),
    first by registry name per resolved transformer."""
    seen, out = set(), []
    for name, entry in sorted(reg.items()):
        path = None if checkpoint_path(entry) is not None else v1_parts.transformer_path(entry)
        if path is None:
            continue
        try:
            real = os.path.normcase(str(path.resolve()))
        except OSError:
            continue
        if real in seen:
            continue
        seen.add(real)
        raw = str(entry.get("path") or "")
        out.append({"name": name, "file": raw.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1],
                    "path": str(path)})
    return out
