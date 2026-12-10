# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repair of a GGUF file whose NVFP4 or FP8 (F8_E4M3) weights have no
``<weight>.scale`` tensor.

llama.cpp releases from b12939 on refuse such a file; earlier ones applied no
scale, which is a scale of 1.0. :func:`ensure_repaired_copy` writes a copy of the
file that holds a scalar F32 ``<weight>.scale`` of 1.0 for each such weight and
nothing else different, so the repaired copy computes what the original computed
on the earlier releases. No tensor is requantised and the original is never
modified. Copies live under ``<data dir>/cache/gguf-scale-repaired/``."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import threading
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from ..debuglog import logger
from .gguf import (
    _GGUF_COPY_CHUNK_BYTES,
    _gguf_header_layout,
    _gguf_read_string_stream,
    split_gguf_parts,
)

_GGML_TYPE_F32 = 0
# ggml_type values whose weights need a scale tensor (ggml_needs_scale).
_TYPES_NEEDING_SCALE = {40: "NVFP4", 43: "F8_E4M3"}

_WEIGHT_SUFFIX = ".weight"
_SCALE_SUFFIX = ".scale"
REPAIR_DIR_NAME = "gguf-scale-repaired"
# Room left on the cache drive after writing a repaired copy.
_FREE_MARGIN_BYTES = 1024 * 1024 * 1024
_META_VERSION = 1


class ScaleRepairImpossible(Exception):
    """A file cannot be repaired; ``str()`` is the reason, ready to show a user."""


class ScaleRepairCancelled(Exception):
    """The cancel event was set while a repaired copy was being written."""


class RepairedCopy(NamedTuple):
    """A repaired copy: its *path*, how many scale tensors it adds (*scales*),
    and whether this call wrote it (*created*) or found it already there."""
    path: Path
    scales: int
    created: bool


def scale_tensor_name(weight_name: str) -> str:
    """The name of the scale tensor of the weight *weight_name*: the name without
    a trailing ``.weight``, plus ``.scale``."""
    base = weight_name[:-len(_WEIGHT_SUFFIX)] if weight_name.endswith(_WEIGHT_SUFFIX) else weight_name
    return base + _SCALE_SUFFIX


def _tensor_entries(f, layout) -> list:
    """The (name, ggml type) of each tensor info of the open file *f*, in file order."""
    f.seek(layout.kv_end)
    out = []
    for _ in range(len(layout.tensor_names)):
        name = _gguf_read_string_stream(f)
        (n_dims,) = struct.unpack("<I", f.read(4))
        f.seek(8 * n_dims, 1)
        (ttype,) = struct.unpack("<I", f.read(4))
        f.seek(8, 1)
        out.append((name, ttype))
    return out


def _missing_scales(entries: list) -> list:
    have = {name for name, _ in entries}
    return [name for name, ttype in entries
            if ttype in _TYPES_NEEDING_SCALE and scale_tensor_name(name) not in have]


def _open_layout(path: Path, f):
    try:
        return _gguf_header_layout(f)
    except (struct.error, IndexError, UnicodeDecodeError, ValueError) as exc:
        raise ScaleRepairImpossible(f"{path.name} is not a readable GGUF file ({exc})") from exc


def weights_missing_scale(path: Path) -> list:
    """The names of the weights of *path* whose type needs a scale tensor and that
    have none. Raises ScaleRepairImpossible for a file that is not a readable GGUF
    v2+ file, and OSError when it cannot be opened."""
    with open(path, "rb") as f:
        layout = _open_layout(path, f)
        try:
            return _missing_scales(_tensor_entries(f, layout))
        except (struct.error, IndexError, UnicodeDecodeError) as exc:
            raise ScaleRepairImpossible(f"{path.name} is not a readable GGUF file ({exc})") from exc


def write_scale_repaired_gguf(src: Path, dst: Path,
                              should_cancel: Optional[Callable[[], bool]] = None) -> int:
    """Write the repaired copy of *src* to *dst* and return how many scale tensors
    it adds. Every metadata entry, tensor info and the tensor data are copied
    unchanged; each weight needing a scale and lacking one gets a tensor info
    and a one-element F32 tensor of 1.0 after the original data.

    Raises ScaleRepairImpossible when *src* is unreadable, truncated or has no
    weight to repair, ScaleRepairCancelled when *should_cancel* returns True, and
    OSError on an I/O failure. *dst* may be partly written when it raises."""
    with open(src, "rb") as f:
        layout = _open_layout(src, f)
        try:
            entries = _tensor_entries(f, layout)
        except (struct.error, IndexError, UnicodeDecodeError) as exc:
            raise ScaleRepairImpossible(f"{src.name} is not a readable GGUF file ({exc})") from exc
        missing = _missing_scales(entries)
        if not missing:
            raise ScaleRepairImpossible(f"{src.name} has no weight that lacks a scale tensor")
        align = layout.alignment
        data_start = layout.info_end + (-layout.info_end % align)
        data_len = os.fstat(f.fileno()).st_size - data_start
        if data_len < 0:
            raise ScaleRepairImpossible(f"{src.name} is truncated: it ends inside its header")
        first_new = data_len + (-data_len % align)
        slot = 4 + (-4 % align)
        added = b""
        for i, weight in enumerate(missing):
            name = scale_tensor_name(weight).encode("utf-8")
            added += (struct.pack("<Q", len(name)) + name + struct.pack("<I", 1)
                      + struct.pack("<Q", 1) + struct.pack("<I", _GGML_TYPE_F32)
                      + struct.pack("<Q", first_new + i * slot))
        f.seek(24)
        kvs = f.read(layout.kv_end - 24)
        infos = f.read(layout.info_end - layout.kv_end)
        head = (b"GGUF" + struct.pack("<I", layout.version)
                + struct.pack("<QQ", len(entries) + len(missing), layout.kv_count)
                + kvs + infos + added)
        head += b"\x00" * (-len(head) % align)
        f.seek(data_start)
        copied = 0
        with open(dst, "wb") as out:
            out.write(head)
            while chunk := f.read(_GGUF_COPY_CHUNK_BYTES):
                if should_cancel is not None and should_cancel():
                    raise ScaleRepairCancelled()
                out.write(chunk)
                copied += len(chunk)
            if copied != data_len:
                raise ScaleRepairImpossible(f"{src.name} changed while it was being copied")
            out.write(b"\x00" * (first_new - data_len))
            out.write((struct.pack("<f", 1.0) + b"\x00" * (slot - 4)) * len(missing))
    _verify_repaired(dst, entries, missing, first_new, slot)
    return len(missing)


def _verify_repaired(dst: Path, entries: list, missing: list, first_new: int, slot: int) -> None:
    """Re-read the written *dst* and raise ScaleRepairImpossible unless it holds
    every original tensor, one F32 scale per repaired weight, and ends exactly
    where the last scale's data does."""
    with open(dst, "rb") as f:
        layout = _open_layout(dst, f)
        names = layout.tensor_names
        expected = [n for n, _ in entries] + [scale_tensor_name(w) for w in missing]
        if list(names) != expected:
            raise ScaleRepairImpossible(f"the repaired copy of {dst.name} does not list the expected tensors")
        data_start = layout.info_end + (-layout.info_end % layout.alignment)
        size = os.fstat(f.fileno()).st_size
        if size != data_start + first_new + slot * len(missing):
            raise ScaleRepairImpossible(f"the repaired copy of {dst.name} has the wrong size")
        f.seek(data_start + first_new)
        for _ in missing:
            if f.read(4) != struct.pack("<f", 1.0):
                raise ScaleRepairImpossible(f"the repaired copy of {dst.name} holds a wrong scale value")
            f.seek(slot - 4, 1)


def _repair_dir() -> Path:
    from ..config import cache_dir
    return cache_dir() / REPAIR_DIR_NAME


def _source_key(src: Path) -> str:
    resolved = os.path.normcase(str(src.resolve()))
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


def _source_meta(src: Path) -> dict:
    st = src.stat()
    return {"version": _META_VERSION, "source": os.path.normcase(str(src.resolve())),
            "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def existing_repaired_copy(src: Path) -> Optional[RepairedCopy]:
    """The repaired copy of *src* written earlier, when its record matches the
    file's current size and modification time, else None. Writes nothing."""
    try:
        out_dir = _repair_dir()
        key = _source_key(src)
        dst = out_dir / f"{key}.gguf"
        record = json.loads((out_dir / f"{key}.json").read_text(encoding="utf-8"))
        meta = _source_meta(src)
        scales = record.pop("scales", None)
        if dst.is_file() and record == meta and isinstance(scales, int):
            return RepairedCopy(dst, scales, False)
    except (OSError, ValueError, AttributeError, RecursionError):
        pass
    return None


def _prune_stale(out_dir: Path) -> None:
    """Delete each repaired copy in *out_dir* whose source file no longer exists,
    and each partly written copy whose writing process has ended. A failure is
    logged and the entry kept."""
    from ..procid import pid_alive

    for meta_path in out_dir.glob("*.json"):
        try:
            source = json.loads(meta_path.read_text(encoding="utf-8")).get("source")
            if not isinstance(source, str) or os.path.exists(source):
                continue
            meta_path.with_suffix(".gguf").unlink(missing_ok=True)
            meta_path.unlink()
            logger.info("gguf scale repair: removed the repaired copy of %s, which no "
                        "longer exists", source)
        except (OSError, ValueError, AttributeError, RecursionError) as exc:
            logger.warning("gguf scale repair: could not check or remove %s (%s)", meta_path, exc)
    for tmp in out_dir.glob("*.tmp"):
        try:
            pid = int(tmp.name.split(".")[1])
            if pid != os.getpid() and not pid_alive(pid):
                tmp.unlink(missing_ok=True)
                logger.info("gguf scale repair: removed the unfinished copy %s", tmp.name)
        except (OSError, ValueError, IndexError) as exc:
            logger.warning("gguf scale repair: could not check or remove %s (%s)", tmp, exc)


def remove_repaired_copy(src: Path) -> None:
    """Delete the repaired copy of *src* and its record, when there is one. A
    failure is logged."""
    try:
        out_dir = _repair_dir()
        key = _source_key(src)
        (out_dir / f"{key}.gguf").unlink(missing_ok=True)
        (out_dir / f"{key}.json").unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("gguf scale repair: could not remove the repaired copy of %s (%s)",
                       src.name, exc)


def ensure_repaired_copy(src: Path, cancel=None,
                         announce: Optional[Callable[[str], None]] = None) -> RepairedCopy:
    """The repaired copy of the GGUF *src*, written first when there is none for
    the file's current size and modification time.

    *cancel* is an object with ``is_set()``; *announce* receives one line before
    a copy is written. Raises ScaleRepairImpossible (message ready to show a
    user) when *src* is a split model, unreadable, has nothing to repair or the
    copy cannot be written for lack of space; ScaleRepairCancelled; OSError on
    another I/O failure."""
    src = Path(src)
    if split_gguf_parts(src.name) is not None:
        raise ScaleRepairImpossible(f"{src.name} is one part of a split model")
    found = existing_repaired_copy(src)
    if found is not None:
        return found
    count = len(weights_missing_scale(src))
    if count == 0:
        raise ScaleRepairImpossible(f"{src.name} has no weight that lacks a scale tensor")
    meta = _source_meta(src)
    key = _source_key(src)
    out_dir = _repair_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    size = meta["size"]
    free = shutil.disk_usage(out_dir).free
    if free < size + _FREE_MARGIN_BYTES:
        raise ScaleRepairImpossible(
            f"a repaired copy of {src.name} needs {size >> 20} MiB in {out_dir} but only "
            f"{free >> 20} MiB is free")
    if announce is not None:
        announce(f"{src.name} has {count} weights stored without the scale tensor current "
                 f"llama.cpp requires; writing a repaired copy once ({size >> 20} MiB)")
    dst = out_dir / f"{key}.gguf"
    tmp = out_dir / f"{key}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        scales = write_scale_repaired_gguf(
            src, tmp, (lambda: cancel.is_set()) if cancel is not None else None)
        os.replace(tmp, dst)
        record_tmp = out_dir / f"{key}.{os.getpid()}.{threading.get_ident()}.json.tmp"
        record_tmp.write_text(json.dumps({**meta, "scales": scales}), encoding="utf-8")
        os.replace(record_tmp, out_dir / f"{key}.json")
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as exc:
            logger.debug("gguf scale repair: could not remove %s (%s)", tmp, exc)
    logger.info("gguf scale repair: %s had %d %s weights without a weight scale; wrote a "
                "repaired copy with a scalar F32 scale of 1.0 for each (no requantisation): %s",
                src.name, scales, "/".join(sorted(_TYPES_NEEDING_SCALE.values())), dst)
    _prune_stale(out_dir)
    return RepairedCopy(dst, scales, True)
