# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conversion of PrismML's GGUF weight types into llama.cpp's Q2_0.

llama.cpp does not read tensor types 142 (PQ2_0), 143 (PTQ1_0) and 144
(PQ1_0). Each holds, per group of 128 or 64 weights, one f16 scale and a value
of at most four levels per weight, all of which a Q2_0 group of 64 holds
exactly. :func:`ensure_converted` writes a copy of the file with those tensors
stored as Q2_0: every weight dequantizes to the same number. The copy lies
under ``<data dir>/cache/gguf-converted/``; the user's file is never modified."""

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
from .gguf import (GGML_TYPE_BLOCKS, _align_up, _gguf_scan_layout, gguf_file_bytes,
                   split_gguf_parts)

_Q2_0 = 42
_Q2_0_BLOCK = 18            # f16 scale, then 64 2-bit codes
_FTYPE_Q2_0 = 41            # llama_ftype of a mostly Q2_0 file
CONVERTIBLE_TYPES = {142: "PQ2_0", 143: "PTQ1_0", 144: "PQ1_0"}

CONVERTED_DIR_NAME = "gguf-converted"
_RECORD = "source.json"
_RECORD_VERSION = 1
# Room left on the cache drive after writing a converted copy.
_FREE_MARGIN_BYTES = 1024 * 1024 * 1024
# Source blocks converted at a time.
_BLOCKS_PER_CHUNK = 64 * 1024


class ConversionImpossible(Exception):
    """A file cannot be converted; ``str()`` is the reason, ready to show a user."""


class ConversionCancelled(Exception):
    """The cancel event was set while a converted copy was being written."""


class ConvertedCopy(NamedTuple):
    """A converted model: the *path* to load, its size in bytes over all parts
    (*size*) and whether this call wrote it (*created*)."""
    path: Path
    size: int
    created: bool


# ------------------------------------------------------------------ #
#  Block conversion                                                   #
# ------------------------------------------------------------------ #

# A sign byte (8 weights, bit set for +1) as two bytes of Q2_0 codes, 00 for -1
# and 10 for +1: the low four weights and the high four.
_SIGN_LOW = bytes(sum(((b >> i) & 1) << (2 * i + 1) for i in range(4)) for b in range(256))
_SIGN_HIGH = bytes(sum(((b >> (i + 4)) & 1) << (2 * i + 1) for i in range(4)) for b in range(256))

# The five base-3 digits packed in one PTQ1_0 byte, each already the Q2_0 code
# of its value, one table per digit and per 2-bit position in the output byte.
_TRIT = [[(((b * power) & 0xFF) * 3) >> 8 for b in range(256)]
         for power in (1, 3, 9, 27, 81)]
_TRIT_AT = [[bytes(code << (2 * slot) for code in digits) for slot in range(4)]
            for digits in _TRIT]


def _ptq1_0_order() -> list:
    """``(source byte, digit)`` of each of the 128 weights of a PTQ1_0 block, in
    weight order. The 24 ``qs`` bytes are read in runs of 16 and 8 bytes, every
    digit of a run before the next digit; the two ``qh`` bytes (at 24, 25) hold
    four digits each."""
    order = []
    start = 0
    for run in (16, 8):
        for digit in range(5):
            order.extend((start + m, digit) for m in range(run))
        start += run
    for digit in range(4):
        order.extend((24 + h, digit) for h in range(2))
    return order


_PTQ_ORDER = _ptq1_0_order()


def _or_bytes(parts: list) -> bytes:
    """The bytewise OR of the equally long byte strings *parts*."""
    total = 0
    for part in parts:
        total |= int.from_bytes(part, "little")
    return total.to_bytes(len(parts[0]), "little")


def convert_blocks(ggml_type: int, data: bytes) -> bytes:
    """*data*, whole blocks of the type *ggml_type* (in ``CONVERTIBLE_TYPES``),
    as Q2_0 blocks holding the same weights."""
    _name, weights, size = GGML_TYPE_BLOCKS[ggml_type]
    n = len(data) // size
    if n * size != len(data):
        raise ValueError("not a whole number of blocks")
    stride = _Q2_0_BLOCK * (weights // 64)
    out = bytearray(n * stride)
    if ggml_type == 142:            # scale, 32 code bytes: two groups share the scale
        for at, source in enumerate((0, 1, *range(2, 18), 0, 1, *range(18, 34))):
            out[at::stride] = data[source::size]
    elif ggml_type == 144:          # scale, 8 sign bytes
        out[0::stride] = data[0::size]
        out[1::stride] = data[1::size]
        for i in range(8):
            signs = data[2 + i::size]
            out[2 + 2 * i::stride] = signs.translate(_SIGN_LOW)
            out[3 + 2 * i::stride] = signs.translate(_SIGN_HIGH)
    else:                           # 24 + 2 digit bytes, then the scale
        columns = [data[i::size] for i in range(26)]
        for group in (0, 1):
            base = group * _Q2_0_BLOCK
            out[base::stride] = data[26::size]
            out[base + 1::stride] = data[27::size]
            for byte in range(16):
                first = group * 64 + byte * 4
                parts = [columns[_PTQ_ORDER[first + slot][0]].translate(
                             _TRIT_AT[_PTQ_ORDER[first + slot][1]][slot])
                         for slot in range(4)]
                out[base + 2 + byte::stride] = _or_bytes(parts)
    return bytes(out)


# ------------------------------------------------------------------ #
#  Files                                                              #
# ------------------------------------------------------------------ #

def _parts(path: Path) -> list[Path]:
    names = split_gguf_parts(path.name)
    return [path.parent / n for n in names] if names else [path]


def _layout(path: Path):
    try:
        with open(path, "rb", buffering=1 << 20) as f:
            return _gguf_scan_layout(f)
    except (struct.error, UnicodeDecodeError, ValueError, OverflowError) as exc:
        raise ConversionImpossible(f"{path.name} is not a readable GGUF file ({exc})") from exc


def _q2_0_bytes(ggml_type: int, size: int) -> int:
    """The bytes *size* bytes of the convertible type *ggml_type* take as Q2_0."""
    _name, weights, block = GGML_TYPE_BLOCKS[ggml_type]
    return size // block * _Q2_0_BLOCK * (weights // 64)


def _file_growth(path: Path) -> int:
    """How many bytes larger the converted copy of the one GGUF file *path* is,
    alignment aside; 0 when it holds no convertible tensor."""
    grown = 0
    for t in _layout(path).tensors:
        if t.ggml_type not in CONVERTIBLE_TYPES:
            continue
        _name, weights, block = GGML_TYPE_BLOCKS[t.ggml_type]
        count = 1
        for d in t.dims:
            count *= d
        size = count // weights * block
        grown += _q2_0_bytes(t.ggml_type, size) - size
    return grown


# {key of a model's files: bytes the conversion adds}, kept in the cache folder
# so each header is parsed once for a file's size and time.
_GROWTH_FILE = "growth.json"
_growth: dict = {}
_growth_loaded = None
_growth_lock = threading.Lock()


def conversion_growth(path: Path) -> int:
    """How many bytes larger the converted copy of the GGUF model at *path* (any
    part of a split one) is than the model: 0 when nothing needs converting, and
    for a file that cannot be read. Never raises."""
    global _growth_loaded
    try:
        parts = _parts(Path(path))
        key = "|".join(f"{os.path.normcase(str(p))}:{p.stat().st_size}:{p.stat().st_mtime_ns}"
                       for p in parts)
        store = _root() / _GROWTH_FILE
    except OSError:
        return 0
    with _growth_lock:
        if _growth_loaded != store:
            _growth.clear()
            try:
                _growth.update(json.loads(store.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError, RecursionError):
                pass
            _growth_loaded = store
        known = _growth.get(key)
    if isinstance(known, int):
        return known
    try:
        known = sum(_file_growth(p) for p in parts)
    except ConversionImpossible:
        known = 0
    except OSError:
        return 0
    with _growth_lock:
        _growth[key] = known
        try:
            store.parent.mkdir(parents=True, exist_ok=True)
            tmp = store.with_name(f"{store.name}.{os.getpid()}.{threading.get_ident()}.part")
            tmp.write_text(json.dumps(_growth), encoding="utf-8")
            os.replace(tmp, store)
        except OSError as exc:
            logger.debug("gguf conversion: could not remember header results (%s)", exc)
    return known


def needs_conversion(path: Path) -> bool:
    """Whether the GGUF model at *path* (any part of a split one) holds a tensor
    of a type in ``CONVERTIBLE_TYPES``. False for a file that cannot be read.
    Never raises."""
    return conversion_growth(path) > 0


def loaded_bytes(path: Path) -> int:
    """The bytes of the files llama.cpp opens for the GGUF model at *path*, every
    part of a split one: the model's own, or its converted copy's when it needs
    one, whether or not that is written yet. 0 when no part exists. Never
    raises."""
    size = gguf_file_bytes(Path(path))
    return size + conversion_growth(path) if size else 0


def _convert_file(src: Path, dst: Path, step: Callable[[int], None],
                  should_cancel: Optional[Callable[[], bool]]) -> None:
    """Write *src* to *dst* with every convertible tensor stored as Q2_0 and
    everything else unchanged. *step* gets the bytes of tensor data read."""
    layout = _layout(src)
    if not layout.alignment_ok:
        raise ConversionImpossible(f"{src.name} has an unusable general.alignment")
    align = layout.alignment
    data_start = _align_up(layout.info_end, align)
    kept_size = os.stat(src).st_size
    sizes = []
    for t in layout.tensors:
        spec = GGML_TYPE_BLOCKS.get(t.ggml_type)
        count = 1
        for d in t.dims:
            count *= d
        if spec is None or not t.dims or t.dims[0] % spec[1]:
            raise ConversionImpossible(f"{src.name}: tensor {t.name!r} cannot be sized")
        sizes.append(count // spec[1] * spec[2])
        if data_start + t.offset + sizes[-1] > kept_size:
            raise ConversionImpossible(f"{src.name} is shorter than its tensors "
                                       "(an incomplete download or a damaged file)")
    with open(src, "rb") as f, open(dst, "wb") as out:
        kvs = bytearray()
        for key, start, end in layout.kv_spans:
            f.seek(start)
            raw = f.read(end - start)
            if key == "general.file_type" and len(raw) >= 8:
                raw = raw[:-4] + struct.pack("<I", _FTYPE_Q2_0)
            kvs += raw
        infos = bytearray()
        offsets = []
        offset = 0
        for t, size in zip(layout.tensors, sizes, strict=True):
            kind = t.ggml_type
            if kind in CONVERTIBLE_TYPES:
                kind = _Q2_0
                size = _q2_0_bytes(t.ggml_type, size)
            name = t.name.encode("utf-8")
            infos += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(t.dims))
            infos += struct.pack(f"<{len(t.dims)}Q", *t.dims)
            infos += struct.pack("<IQ", kind, offset)
            offsets.append(offset)
            offset += _align_up(size, align)
        head = (b"GGUF" + struct.pack("<I", layout.version)
                + struct.pack("<QQ", len(layout.tensors), len(layout.kv_spans))
                + bytes(kvs) + bytes(infos))
        out_start = _align_up(len(head), align)
        out.write(head + bytes(out_start - len(head)))
        for t, size, new_offset in zip(layout.tensors, sizes, offsets, strict=True):
            out.write(bytes(out_start + new_offset - out.tell()))
            f.seek(data_start + t.offset)
            block = GGML_TYPE_BLOCKS[t.ggml_type][2]
            remaining = size
            while remaining > 0:
                if should_cancel is not None and should_cancel():
                    raise ConversionCancelled()
                chunk = f.read(min(remaining, block * _BLOCKS_PER_CHUNK))
                if not chunk:
                    raise ConversionImpossible(f"{src.name} changed while it was being read")
                remaining -= len(chunk)
                out.write(convert_blocks(t.ggml_type, chunk)
                          if t.ggml_type in CONVERTIBLE_TYPES else chunk)
                step(len(chunk))
        out.write(bytes(_align_up(out.tell(), align) - out.tell()))
        out.flush()
        os.fsync(out.fileno())


def _root() -> Path:
    from ..config import cache_dir
    return cache_dir() / CONVERTED_DIR_NAME


def _folder(src: Path) -> Path:
    resolved = os.path.normcase(str(src.resolve()))
    return _root() / hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


def _record_of(src: Path) -> dict:
    parts = []
    for p in _parts(src):
        st = p.stat()
        parts.append([p.name, st.st_size, st.st_mtime_ns])
    return {"version": _RECORD_VERSION, "source": os.path.normcase(str(src.resolve())),
            "parts": parts}


def existing_converted(src: Path) -> Optional[ConvertedCopy]:
    """The converted copy of *src* written earlier, when it matches the files'
    current sizes and modification times, else None. Writes nothing."""
    try:
        src = Path(src)
        folder = _folder(src)
        record = json.loads((folder / _RECORD).read_text(encoding="utf-8"))
        written = record.pop("written")
        if record != _record_of(src):
            return None
        sizes = [(folder / name).stat().st_size for name, _s, _m in record["parts"]]
        if sizes != written:
            return None
        return ConvertedCopy(folder / src.name, sum(sizes), False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def _staging_folders(folder: Path) -> list:
    """The unfinished copies written for the source whose copy is *folder*."""
    return list(folder.parent.glob(f"{folder.name}.*.tmp"))


def remove_converted(src: Path) -> None:
    """Delete the converted copy of *src*, when there is one. A failure is
    logged."""
    try:
        folder = _folder(Path(src))
        for old in [folder, *_staging_folders(folder)]:
            if old.is_dir():
                shutil.rmtree(old)
        folder.with_suffix(".lock").unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("gguf conversion: could not remove the converted copy of %s (%s)",
                       Path(src).name, exc)


def _registered_sources() -> set:
    """The resolved paths of every registered model's file."""
    from localm.config import load_registry
    from . import _entry_path

    out = set()
    for entry in load_registry().values():
        path = _entry_path(entry)
        if path:
            out.add(os.path.normcase(str(Path(path).resolve())))
    return out


def _prune_orphans() -> None:
    """Delete each converted copy whose source file is gone and no longer
    registered (a registered model on a drive that is not there keeps its copy),
    and each unfinished one whose writing process has ended."""
    from ..procid import pid_alive

    try:
        registered = _registered_sources()
    except Exception as exc:  # noqa: BLE001 - without the registry, no copy is deleted.
        logger.warning("gguf conversion: could not read the registry (%s); no copy was "
                       "deleted", exc)
        registered = None
    for folder in _root().iterdir():
        if not folder.is_dir():
            continue
        if folder.name.endswith(".tmp"):
            try:
                pid = int(folder.name.split(".")[1])
                if pid != os.getpid() and not pid_alive(pid):
                    shutil.rmtree(folder)
                    logger.info("gguf conversion: removed the unfinished copy %s", folder.name)
            except (OSError, ValueError, IndexError) as exc:
                logger.debug("gguf conversion: left %s alone (%s)", folder, exc)
            continue
        try:
            source = json.loads((folder / _RECORD).read_text(encoding="utf-8"))["source"]
            if (registered is not None and source not in registered
                    and not os.path.exists(source)):
                shutil.rmtree(folder)
                logger.info("gguf conversion: removed the copy of %s, which no longer exists",
                            source)
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            logger.debug("gguf conversion: left %s alone (%s)", folder, exc)


# The conversions running in this process: {model file name: percent done}.
_running: dict = {}


def current_conversion() -> Optional[dict]:
    """``{"model": file name, "pct": 0-100}`` of a conversion running in this
    process, or None."""
    for name, pct in list(_running.items()):
        return {"model": name, "pct": pct}
    return None


def ensure_converted(src: Path, cancel=None,
                     announce: Optional[Callable[[str], None]] = None,
                     progress: Optional[Callable[[int, int], None]] = None) -> ConvertedCopy:
    """The converted copy of the GGUF model *src*, written first when there is
    none for the files' current sizes and times. Every part of a split model is
    written, under its own name, in one folder.

    *cancel* is an object with ``is_set()``; *announce* receives one line before
    writing starts; *progress* is called as ``(bytes_done, bytes_total)``.
    Raises ConversionImpossible (message ready to show a user),
    ConversionCancelled, or OSError on another I/O failure."""
    from filelock import FileLock, Timeout

    src = Path(src)
    found = existing_converted(src)
    if found is not None:
        return found
    try:
        parts = _parts(src)
        record = _record_of(src)
    except OSError as exc:
        raise ConversionImpossible(f"{src.name} could not be read ({exc})") from exc
    total = sum(size for _n, size, _m in record["parts"])
    folder = _folder(src)
    _root().mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(folder.with_suffix(".lock")))
    while True:
        if cancel is not None and cancel.is_set():
            raise ConversionCancelled()
        try:
            lock.acquire(timeout=1)
            break
        except Timeout:
            continue
    try:
        found = existing_converted(src)
        if found is not None:
            return found
        # The lock is held, so no other writer of this source's copy is alive.
        for old in _staging_folders(folder):
            shutil.rmtree(old, ignore_errors=True)
        shutil.rmtree(folder, ignore_errors=True)
        _prune_orphans()
        need = total + conversion_growth(src)
        free = shutil.disk_usage(_root()).free
        if free < need + _FREE_MARGIN_BYTES:
            raise ConversionImpossible(
                f"converting {src.name} needs about {need >> 20} MiB in {_root()} but only "
                f"{free >> 20} MiB is free")
        if announce is not None:
            announce(f"Converting {src.name} once, because llama.cpp cannot read its weight "
                     f"format: writing about {need >> 20} MiB to {_root()}. The weights keep "
                     "their exact values and your file is not changed.")
        staging = folder.with_name(f"{folder.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        staging.mkdir()
        done = 0

        def _step(n: int) -> None:
            nonlocal done
            done = min(total, done + n)
            _running[src.name] = done * 100 // total if total else 100
            if progress is not None:
                progress(done, total)

        _running[src.name] = 0
        try:
            for part in parts:
                _convert_file(part, staging / part.name, _step,
                              cancel.is_set if cancel is not None else None)
            if record != _record_of(src):
                raise ConversionImpossible(f"{src.name} changed while it was being converted")
            written = [(staging / part.name).stat().st_size for part in parts]
            (staging / _RECORD).write_text(json.dumps({**record, "written": written}),
                                           encoding="utf-8")
            os.rename(staging, folder)
        finally:
            _running.pop(src.name, None)
            shutil.rmtree(staging, ignore_errors=True)
    finally:
        lock.release()
    copy = existing_converted(src)
    if copy is None:
        raise ConversionImpossible(f"the converted copy of {src.name} did not stay in place")
    return copy._replace(created=True)
