# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conversion of PrismML's GGUF weight types into llama.cpp's Q2_0.

llama.cpp does not read, in every build, tensor types 142 (PQ2_0), 143 (PTQ1_0) and 144
(PQ1_0). Each holds, per group of 128 or 64 weights, one f16 scale and a value
of at most four levels per weight, all of which a Q2_0 group of 64 holds
exactly. A converted file stores those tensors as Q2_0: every weight
dequantizes to the same number. Nothing is converted without the user
choosing how: :func:`convert_to_copy` writes a new file (beside a model that is localm's, else in
localm's models folder),
:func:`convert_in_place` replaces the model's own file."""

from __future__ import annotations

import contextlib
import glob
import hashlib
import os
import re
import shutil
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from ..debuglog import logger
from .gguf import GGML_TYPE_BLOCKS, _align_up, _gguf_scan_layout, split_gguf_parts

_Q2_0 = 42
_Q2_0_BLOCK = 18            # f16 scale, then 64 2-bit codes
_FTYPE_Q2_0 = 41            # llama_ftype of a mostly Q2_0 file
CONVERTIBLE_TYPES = {142: "PQ2_0", 143: "PTQ1_0", 144: "PQ1_0"}
# PrismML types no conversion into Q2_0 keeps the values of: each block has its
# own offset besides its scale, and Q2_0 has no place for one.
UNCONVERTIBLE_TYPES = {145: "PQ2_0M"}

# The words a converted copy's name carries, and the suffix of a file being
# written.
_COPY_MARK = "-converted-Q2_0"
_TMP_SUFFIX = ".converting"
# The suffix of an original kept while the parts of a split model are replaced.
_KEPT_SUFFIX = ".before-converting"
# The two ways to convert.
MODES = ("copy", "in_place")
# Room left on the drive after writing a converted file.
_FREE_MARGIN_BYTES = 1024 * 1024 * 1024
# Source blocks converted at a time.
_BLOCKS_PER_CHUNK = 64 * 1024


class ConversionImpossible(Exception):
    """A file cannot be converted; ``str()`` is the reason, ready to show a user."""


class ConversionCancelled(Exception):
    """The cancel event was set while a converted copy was being written."""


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
    """How many bytes larger the converted form of the one GGUF file *path* is,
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


# {(path, size, time of each part): bytes the conversion adds}
_growth: dict = {}


# {(loader identity, ggml type): whether that llama.cpp runtime reads the type}
_runtime_reads: dict = {}


def _probe_file(path: Path, ggml_type: int) -> None:
    """Write a GGUF file at *path* that holds one zeroed block of the type *ggml_type*."""
    _name, weights, block = GGML_TYPE_BLOCKS[ggml_type]

    def _string(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
              + _string("general.architecture") + struct.pack("<I", 8) + _string("llama")
              + _string("probe") + struct.pack("<IQIQ", 1, weights, ggml_type, 0))
    path.write_bytes(header + bytes(-len(header) % 32) + bytes(block))


def runtime_reads_type(ggml_type: int) -> bool:
    """Whether the llama.cpp runtime localm loads right now reads the tensor type *ggml_type*,
    asked with a file of one such block (``unread_tensors.ask_loader``). The answer is remembered
    until the runtime changes. False when the runtime cannot be identified or asked, and that is
    not remembered. Never raises."""
    from . import unread_tensors
    try:
        key = (unread_tensors.loader_identity(), ggml_type)
        if key not in _runtime_reads:
            with tempfile.TemporaryDirectory(prefix="localm-type-probe-") as folder:
                probe = Path(folder, "probe.gguf")
                _probe_file(probe, ggml_type)
                answer = unread_tensors.ask_loader(probe)
            if not answer.answered and key[0] != "llama.cpp none":
                return False
            refused = (f"tensor type {ggml_type}" in answer.reason
                       or f"invalid ggml type {ggml_type}" in answer.reason)
            _runtime_reads[key] = answer.answered and not refused
    except OSError as exc:
        logger.debug("could not ask the runtime about tensor type %s: %s", ggml_type, type(exc).__name__)
        return False
    return _runtime_reads[key]


def conversion_growth(path: Path) -> int:
    """How many bytes larger the converted form of the GGUF model at *path* (any
    part of a split one) is than the model: 0 when nothing needs converting, and
    for a file that cannot be read. Answers from memory while the files keep
    their size and time. Never raises."""
    try:
        parts = _parts(Path(path))
        key = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in parts)
    except (OSError, ValueError):
        return 0
    known = _growth.get(key)
    if known is None:
        try:
            known = sum(_file_growth(p) for p in parts)
        except ConversionImpossible:
            known = 0
        except OSError:
            return 0
        _growth[key] = known
    return known


def _convertible_types(path: Path) -> set:
    """The types of ``CONVERTIBLE_TYPES`` the model at *path* holds; empty for a file that
    cannot be read."""
    try:
        return {t.ggml_type for part in _parts(Path(path)) for t in _layout(part).tensors
                if t.ggml_type in CONVERTIBLE_TYPES}
    except (ConversionImpossible, OSError, ValueError):
        return set()


# {(path, size, time of each part): the unconvertible types the model holds}
_blocked: dict = {}


def _unconvertible_types(path: Path) -> frozenset:
    """The types of ``UNCONVERTIBLE_TYPES`` the model at *path* holds; empty for a file that
    cannot be read. Answers from memory while the files keep their size and time."""
    try:
        parts = _parts(Path(path))
        key = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in parts)
        held = _blocked.get(key)
        if held is None:
            held = frozenset(t.ggml_type for part in parts for t in _layout(part).tensors
                             if t.ggml_type in UNCONVERTIBLE_TYPES)
            _blocked[key] = held
    except (ConversionImpossible, OSError, ValueError):
        return frozenset()
    return held


def unconvertible_message(path: str | Path, name: Optional[str] = None) -> Optional[str]:
    """Why the GGUF model at *path* can neither be loaded nor converted: it holds a type of
    ``UNCONVERTIBLE_TYPES`` that the llama.cpp runtime in use does not read. None otherwise.
    Never raises."""
    held = sorted(t for t in _unconvertible_types(Path(path)) if not runtime_reads_type(t))
    if not held:
        return None
    kinds = ", ".join(UNCONVERTIBLE_TYPES[t] for t in held)
    return (f"{name or Path(path).name} holds PrismML {kinds} tensors. The llama.cpp runtime in use "
            "cannot read them and localm cannot convert them: each of their blocks stores an offset "
            "that llama.cpp's 2-bit format has no place for, so no conversion keeps the values. Use "
            "this model in another format.")


def needs_conversion(path: Path) -> bool:
    """Whether the GGUF model at *path* (any part of a split one) holds a tensor
    of a type in ``CONVERTIBLE_TYPES`` that the llama.cpp runtime in use does not
    read (``runtime_reads_type``) and can be converted. False for a file that cannot
    be read and for one ``unconvertible_message`` names. Never raises."""
    if conversion_growth(path) <= 0 or unconvertible_message(path):
        return False
    return not all(runtime_reads_type(t) for t in _convertible_types(path))


def needs_conversion_message(path: str | Path, name: Optional[str] = None) -> str:
    """Why the model at *path*, registered as *name*, cannot be loaded as it is,
    and how to convert it."""
    return (f"{Path(path).name} stores its weights in a format llama.cpp cannot read. "
            "Convert it first, either in place or as a copy in LocaLM's models folder: click Convert on "
            f"the model's card on the Models page, or run: localm convert {name or '<model>'}")


def _converted(src: Path, step: Callable[[int], None],
               should_cancel: Optional[Callable[[], bool]]):
    """The converted form of the one GGUF file *src*, every convertible tensor stored as Q2_0 and
    everything else unchanged: its bytes in order, as ``(piece, piece is tensor data)``. *step*
    gets the bytes of tensor data read."""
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
    with open(src, "rb") as f:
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
        yield head + bytes(out_start - len(head)), False
        written = out_start
        for t, size, new_offset in zip(layout.tensors, sizes, offsets, strict=True):
            yield bytes(out_start + new_offset - written), False
            written = out_start + new_offset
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
                data = (convert_blocks(t.ggml_type, chunk)
                        if t.ggml_type in CONVERTIBLE_TYPES else chunk)
                yield data, True
                written += len(data)
                step(len(chunk))
        yield bytes(_align_up(written, align) - written), False


def _convert_file(src: Path, dst: Path, step: Callable[[int], None],
                  should_cancel: Optional[Callable[[], bool]]) -> str:
    """Write the converted form of *src* (:func:`_converted`) to *dst* and return the sha256
    of the tensor data written."""
    digest = hashlib.sha256()
    with open(dst, "wb") as out:
        for piece, is_tensor_data in _converted(src, step, should_cancel):
            if is_tensor_data:
                digest.update(piece)
            out.write(piece)
        out.flush()
        os.fsync(out.fileno())
    return digest.hexdigest()


def _holds_conversion_of(path: Path, src: Path, step: Callable[[int], None],
                         should_cancel: Optional[Callable[[], bool]]) -> bool:
    """Whether the file at *path* is, byte for byte, the converted form of the one GGUF file
    *src*. False when *path* cannot be opened or read; an OSError of *src* is raised."""
    def _not_read(exc: OSError) -> bool:
        logger.debug("gguf conversion: %s is not taken as the copy (%s)", path.name, exc)
        return False

    try:
        f = open(path, "rb")
    except OSError as exc:
        return _not_read(exc)
    with f:
        for piece, _is_tensor_data in _converted(src, step, should_cancel):
            try:
                found = f.read(len(piece))
            except OSError as exc:
                return _not_read(exc)
            if found != piece:
                return False
        try:
            return not f.read(1)
        except OSError as exc:
            return _not_read(exc)


# ------------------------------------------------------------------ #
#  Writing                                                            #
# ------------------------------------------------------------------ #

def copy_path(src: Path, number: int = 1) -> Path:
    """Where the converted copy of the GGUF model *src* goes: beside it, under
    its name with ``-converted-Q2_0`` (ahead of a split model's part number).
    *number* 2 and up adds ``-<number>`` behind those words."""
    src = Path(src)
    part = re.search(r"-\d{5}-of-\d{5}$", src.stem)
    cut = part.start() if part else len(src.stem)
    mark = _COPY_MARK if number == 1 else f"{_COPY_MARK}-{number}"
    return src.with_name(src.stem[:cut] + mark + src.stem[cut:] + src.suffix)


def _data_digest(path: Path) -> str:
    """The sha256 of the tensor data of the GGUF file *path*, tensor by tensor."""
    layout = _layout(path)
    start = _align_up(layout.info_end, layout.alignment)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for t in layout.tensors:
            _name, weights, block = GGML_TYPE_BLOCKS[t.ggml_type]
            count = 1
            for d in t.dims:
                count *= d
            remaining = count // weights * block
            f.seek(start + t.offset)
            while remaining > 0:
                chunk = f.read(min(remaining, 1 << 22))
                if not chunk:
                    raise ConversionImpossible(f"{path.name} ends inside tensor {t.name!r}")
                digest.update(chunk)
                remaining -= len(chunk)
    return digest.hexdigest()


def _check(written: Path, source: Path, digest: str) -> None:
    """Re-read the converted file *written* and raise ConversionImpossible unless
    it lists *source*'s tensors, none of them of a convertible type, and holds
    the data whose sha256 was *digest* when it was written."""
    new, old = _layout(written), _layout(source)
    if ([(t.name, t.dims) for t in new.tensors] != [(t.name, t.dims) for t in old.tensors]
            or any(t.ggml_type in CONVERTIBLE_TYPES for t in new.tensors)):
        raise ConversionImpossible(f"the converted form of {source.name} does not list the "
                                   "expected tensors")
    if _data_digest(written) != digest:
        raise ConversionImpossible(f"the converted form of {source.name} did not read back "
                                   "as it was written")


def _remove_unfinished(folder: Path, names: list) -> None:
    """Delete each unfinished converted file of *names* in *folder* whose writing
    process has ended."""
    from ..procid import pid_alive

    for name in names:
        for tmp in folder.glob(f"{glob.escape(name)}.*{_TMP_SUFFIX}"):
            try:
                pid = int(tmp.name[len(name) + 1:].split(".")[0])
                if pid != os.getpid() and not pid_alive(pid):
                    tmp.unlink(missing_ok=True)
                    logger.info("gguf conversion: removed the unfinished file %s", tmp.name)
            except (OSError, ValueError) as exc:
                logger.debug("gguf conversion: left %s alone (%s)", tmp, exc)


# The conversions running in this process: {model file name: percent done}.
_running: dict = {}


def current_conversion() -> Optional[dict]:
    """``{"model": file name, "pct": 0-100}`` of a conversion running in this
    process, or None."""
    for name, pct in list(_running.items()):
        return {"model": name, "pct": pct}
    return None


@contextlib.contextmanager
def _locked(src: Path, cancel):
    """Hold the cross-process lock for converting *src*. Raises
    ConversionCancelled when *cancel* is set while waiting."""
    from filelock import FileLock, Timeout

    from ..config import cache_dir

    folder = cache_dir() / "gguf-convert-locks"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.path.normcase(str(src.resolve())).encode("utf-8")).hexdigest()[:16]
    lock = FileLock(str(folder / f"{key}.lock"))
    while True:
        if cancel is not None and cancel.is_set():
            raise ConversionCancelled()
        try:
            lock.acquire(timeout=1)
            break
        except Timeout:
            continue
    try:
        yield
    finally:
        lock.release()


def _write_converted(src: Path, targets: dict, cancel, announce, progress, how: str,
                     place: Optional[Callable[[dict], dict]] = None) -> dict:
    """Write the converted form of each part of *src* to a file beside its target, check
    every one, then move each to ``targets[part]``. Nothing is moved, and every
    written file is deleted, unless all parts wrote and checked. *how* ends the
    announced line. *place*, given the written files by part, moves them instead and
    returns the paths they got by part. Returns the paths by part."""
    parts = list(targets)
    sizes = [p.stat().st_size for p in parts]
    total = sum(sizes)
    need = total + conversion_growth(src)
    into = targets[parts[0]].parent
    free = shutil.disk_usage(into).free
    if free < need + _FREE_MARGIN_BYTES:
        raise ConversionImpossible(
            f"converting {src.name} needs about {need >> 20} MiB free in {into} but only "
            f"{free >> 20} MiB is free")
    _remove_unfinished(into, [targets[p].name for p in parts])
    if announce is not None:
        announce(f"Converting {src.name}, because llama.cpp cannot read its weight format: "
                 f"writing about {need >> 20} MiB in {into}. The weights keep their exact "
                 f"values. {how}")
    written = {p: targets[p].with_name(f"{targets[p].name}.{os.getpid()}.{threading.get_ident()}"
                                       f"{_TMP_SUFFIX}") for p in parts}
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
            digest = _convert_file(part, written[part], _step,
                                   cancel.is_set if cancel is not None else None)
            _check(written[part], part, digest)
        if place is not None:
            return place(written)
        _put_in_place(written, targets)
        return targets
    finally:
        _running.pop(src.name, None)
        for tmp in written.values():
            try:
                tmp.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("gguf conversion: could not delete %s (%s)", tmp, exc)


def _put_in_place(written: dict, targets: dict) -> None:
    """Move each written file of *written* to its path in *targets*. All or none: when one
    cannot be moved, the files already moved are taken out again and the files they replaced
    are put back. Raises ConversionImpossible, whose text names any file that could not be
    put back and where its original content is."""
    placed: list = []
    several = len(targets) > 1
    from .found_scan import in_use_by_the_check
    for part, target in targets.items():
        kept = None
        try:
            if several and target.exists():
                kept = target.with_name(f"{target.name}.{os.getpid()}.{time.time_ns()}{_KEPT_SUFFIX}")
                if kept.exists():
                    raise FileExistsError(f"{kept.name} already exists")
                try:
                    os.link(target, kept)
                except OSError:
                    in_use_by_the_check(target, os.replace, target, kept)
            in_use_by_the_check(target, os.replace, written[part], target)
        except OSError as exc:
            stuck = _take_back([*placed, (target, kept)] if kept else placed)
            left = f" Not restored: {', '.join(stuck)}." if stuck else " No file of the model was changed."
            raise ConversionImpossible(
                f"{target.name} could not be put in place ({exc}).{left} Close any program that has "
                "it open and convert again.") from exc
        placed.append((target, kept))
    for _target, kept in placed:
        if kept is not None:
            try:
                kept.unlink()
            except OSError as exc:
                logger.warning("gguf conversion: could not delete %s (%s)", kept, exc)


def _take_back(placed: list) -> list:
    """Undo :func:`_put_in_place` for *placed* ``(target, kept original or None)`` pairs; the
    descriptions of those that could not be undone."""
    stuck = []
    for target, kept in reversed(placed):
        try:
            if kept is None:
                target.unlink(missing_ok=True)
            else:
                os.replace(kept, target)
                # POSIX rename leaves both names when they are links to the same file.
                kept.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("gguf conversion: could not restore %s (%s)", target, exc)
            stuck.append(f"{target.name}" + (f" (its original is {kept.name})" if kept else ""))
    return stuck


def _listed_files() -> set:
    """The files the models on the list have, present or not, as ``normcase`` of the real path."""
    from localm.config import load_registry
    from .registry import _entry_path

    return {os.path.normcase(os.path.realpath(path)) for path in map(_entry_path, load_registry().values()) if path}


def _is_taken(path: Path, listed: set) -> bool:
    return os.path.lexists(path) or os.path.normcase(os.path.realpath(path)) in listed


def _place_new(written: dict, names: Callable[[int], dict], number: int, listed: set) -> dict:
    """Move each written file of *written* to its path in ``names(n)``, for the first ``n`` from
    *number* on at which no name is taken, and return those paths by part. No file is replaced.
    All or none: raises ConversionImpossible when one cannot be moved."""
    from . import placing

    while True:
        targets = names(number)
        number += 1
        if any(_is_taken(t, listed) for t in targets.values()):
            continue
        placed: list = []
        moving = next(iter(targets.values()))
        try:
            for part, tmp in written.items():
                moving = targets[part]
                placing.move_new(tmp, moving)
                placed.append(part)
            return targets
        except OSError as exc:
            stuck = []
            for back in placed:
                try:
                    placing.move_new(targets[back], written[back])
                except OSError as failed:
                    logger.warning("gguf conversion: could not take %s away again (%s)", targets[back], failed)
                    stuck.append(targets[back].name)
            if stuck or not isinstance(exc, FileExistsError):
                left = f" Not restored: {', '.join(stuck)}." if stuck else " No file of the model was changed."
                raise ConversionImpossible(
                    f"{moving.name} could not be put in place ({exc}).{left} Close any program that has "
                    "it open and convert again.") from exc


def _existing_parts(src: Path) -> list[Path]:
    parts = _parts(src)
    missing = [p.name for p in parts if not p.is_file()]
    if missing:
        raise ConversionImpossible(f"{src.name} is missing part(s): {', '.join(missing)}")
    return parts


def _refuse_unconvertible(src: Path) -> None:
    """Raise ConversionImpossible, before anything is written, for a model
    ``unconvertible_message`` names."""
    reason = unconvertible_message(src)
    if reason:
        raise ConversionImpossible(reason)


def _is_copy(targets: dict, cancel, progress) -> bool:
    """Whether every ``targets[part]`` is the converted form of that *part*. *progress* is
    called as ``(bytes_done, bytes_total)`` of the parts read."""
    total = sum(p.stat().st_size for p in targets)
    done = 0
    name = next(iter(targets)).name

    def _step(n: int) -> None:
        nonlocal done
        done = min(total, done + n)
        _running[name] = done * 100 // total if total else 100
        if progress is not None:
            progress(done, total)

    _running[name] = 0
    try:
        return all(_holds_conversion_of(target, part, _step, cancel.is_set if cancel is not None else None)
                   for part, target in targets.items())
    finally:
        _running.pop(name, None)


def convert_to_copy(src: Path, cancel=None, announce: Optional[Callable[[str], None]] = None,
                    progress: Optional[Callable[[int, int], None]] = None,
                    folder: Optional[Path] = None) -> Path:
    """Write the converted copy of the GGUF model *src* into *folder* (every part of a split
    one) and return its path (named by :func:`copy_path`). Without *folder* it goes where
    localm may write (``registry.writable_folder``), and is noted as localm's. No file is
    replaced: a name that a file has, or that a model on the list has for its file, moves the
    copy to the next number. Files that are byte for byte the converted form of *src* are
    returned as they are, in *folder* or beside *src*.

    *cancel* is an object with ``is_set()``; *announce* receives one line before
    writing starts; *progress* is called as ``(bytes_done, bytes_total)``.
    Raises ConversionImpossible (message ready to show a user),
    ConversionCancelled, or OSError on another I/O failure."""
    from . import placing
    from .registry import writable_folder

    src = Path(src)
    parts = _existing_parts(src)
    _refuse_unconvertible(src)
    if folder is None:
        import localm.model_manager as _mm

        _mm.ensure_dirs()
        folder = writable_folder(src)

    def _names(number: int, where: Path = folder) -> dict:
        return {p: where / copy_path(p, number).name for p in parts}

    with _locked(src, cancel):
        listed = _listed_files()
        if folder.resolve() != src.parent.resolve():
            number = 1
            while all(os.path.lexists(t) for t in _names(number, src.parent).values()):
                beside = _names(number, src.parent)
                if _is_copy(beside, cancel, progress):
                    return beside[parts[0]]
                number += 1
        number = 1
        while True:
            targets = _names(number)
            if not any(_is_taken(t, listed) for t in targets.values()):
                break
            if all(os.path.lexists(t) for t in targets.values()) and _is_copy(targets, cancel, progress):
                return targets[parts[0]]
            number += 1
        targets = _write_converted(src, targets, cancel, announce, progress, "Your file is not changed.",
                                   lambda written: _place_new(written, _names, number, listed))
        for copy in targets.values():
            placing.note_own(copy)
    return targets[parts[0]]


def convert_in_place(src: Path, cancel=None, announce: Optional[Callable[[str], None]] = None,
                     progress: Optional[Callable[[int, int], None]] = None) -> Path:
    """Replace the GGUF model *src* (every part of a split one) with its
    converted form, and return *src*. Each part is written beside itself and
    checked first, so a failure or a cancel leaves every file as it was.

    The arguments and what it raises are :func:`convert_to_copy`'s."""
    src = Path(src)
    parts = _existing_parts(src)
    _refuse_unconvertible(src)
    with _locked(src, cancel):
        if not needs_conversion(src):
            return src
        _write_converted(src, {p: p for p in parts}, cancel, announce, progress,
                         "The file is replaced only once the new one is written and checked.")
    return src
