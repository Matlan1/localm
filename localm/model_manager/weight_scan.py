# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity scan of the weight files that are not GGUF: safetensors, and
PyTorch pickle checkpoints.

A safetensors file is checked to account for every byte: its header, then the
tensors' byte ranges one after another, each the size its dtype and shape give,
and nothing after the last one.

A checkpoint is checked without unpickling it: every global its pickles name,
and every byte of the zip archive belonging to a member a checkpoint has."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

from .ckpt_tensors import open_capped_zip, pickle_globals, read_member_capped
from .gguf import _fmt_bytes, _sniff_trailing
from .template_lint import SEVERITY_HIGH, SEVERITY_MEDIUM, Finding, ScanReport

SAFETENSORS_SUFFIXES = (".safetensors", ".sft")
PICKLE_SUFFIXES = (".pth", ".pt", ".ckpt")

# The largest header the safetensors library itself accepts.
_ST_MAX_HEADER = 100 * 1000 * 1000
_ST_MAX_METADATA_VALUE = 4 * 1024 * 1024
_ST_DTYPE_BITS = {
    "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "U8": 8, "I8": 8,
    "F8_E5M2": 8, "F8_E4M3": 8, "F8_E5M2FNUZ": 8, "F8_E4M3FNUZ": 8, "F8_E8M0": 8,
    "I16": 16, "U16": 16, "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32,
    "C64": 64, "F64": 64, "I64": 64, "U64": 64,
}

_PICKLE_MAX_BYTES = 256 * 1024 * 1024
_PICKLE_MAX_OPS = 50_000_000
# The globals torch.save and numpy write for tensors and plain values.
_PICKLE_SAFE_GLOBALS = frozenset(
    {("collections", "OrderedDict"), ("torch", "Size"), ("torch", "device"),
     ("torch.nn.parameter", "Parameter"), ("numpy", "dtype"), ("numpy", "ndarray"),
     ("_codecs", "encode")}
    | {("torch._utils", n) for n in (
        "_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter",
        "_rebuild_parameter_with_state", "_rebuild_qtensor", "_rebuild_sparse_tensor",
        "_rebuild_meta_tensor_no_storage")}
    | {(m, n) for m in ("numpy.core.multiarray", "numpy._core.multiarray")
       for n in ("scalar", "_reconstruct")})
_TORCH_DTYPES = frozenset({
    "float16", "float32", "float64", "bfloat16", "int8", "uint8", "int16", "int32",
    "int64", "bool", "complex64", "complex128"})
# Modules whose globals start programs, open files or connections, or import code.
_PICKLE_EXEC_MODULES = frozenset({
    "os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "builtins",
    "__builtin__", "importlib", "runpy", "code", "ctypes", "multiprocessing",
    "webbrowser", "pty", "pickle", "marshal", "operator", "functools", "torch.hub",
    "urllib.request", "requests", "http.client", "asyncio", "pip"})
# Member names torch.save writes into a checkpoint archive.
_CKPT_MEMBERS = ("data.pkl", "constants.pkl", "version", "byteorder", ".format_version",
                 ".storage_alignment", ".data/serialization_id")


def scan_safetensors(path: Path) -> ScanReport:
    """Check that every byte of the safetensors file *path* belongs to its
    header or to exactly one tensor of the size the header declares. Never
    raises for the file: one that cannot be read or parsed gives a report whose
    ``incomplete`` says why."""
    report = ScanReport(path=str(path))
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(8)
            n = struct.unpack("<Q", head)[0] if len(head) == 8 else None
            if n is None or n > _ST_MAX_HEADER or 8 + n > size:
                report.incomplete.append(f"{path.name}: the safetensors header length is "
                                         "missing or impossible")
                return report
            try:
                header = json.loads(f.read(n).decode("utf-8"))
                entries = []
                for name, info in header.items():
                    if name == "__metadata__":
                        continue
                    begin, end = info["data_offsets"]
                    entries.append((begin, end, name, info["dtype"], info["shape"]))
                entries.sort()
                metadata = header.get("__metadata__") or {}
                _check_st_entries(report, path, entries, size - 8 - n)
                for key, value in metadata.items():
                    if len(str(value)) > _ST_MAX_METADATA_VALUE:
                        report.findings.append(Finding(
                            "safetensors-metadata-payload", SEVERITY_HIGH,
                            f"{path.name}: the metadata value {key!r} holds "
                            f"{_fmt_bytes(len(str(value)))}; no loader needs it"))
            except (UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError,
                    RecursionError) as exc:
                report.incomplete.append(f"{path.name}: the safetensors header could not be "
                                         f"parsed ({type(exc).__name__})")
                return report
            data_end = 8 + n + (entries[-1][1] if entries else 0)
            if size > data_end:
                report.findings.append(Finding(
                    "safetensors-trailing-data", SEVERITY_HIGH,
                    f"{path.name}: {_fmt_bytes(size - data_end)} of data follow the last "
                    "tensor, where no loader reads; " + _sniff_trailing(f, data_end, size),
                    f"bytes {data_end}-{size}"))
            report.checked.append(f"{path.name}: {len(entries)} tensor(s), {_fmt_bytes(size)} "
                                  "accounted for")
    except OSError as exc:
        report.incomplete.append(f"{path.name} could not be read ({exc})")
    return report


def _check_st_entries(report: ScanReport, path: Path, entries: list, data_len: int) -> None:
    """Add to *report* what is wrong with the sorted ``(begin, end, name, dtype,
    shape)`` *entries* over a data section of *data_len* bytes."""
    pos = gap = 0
    unknown, wrong = [], []
    overlap = False
    for begin, end, name, dtype, shape in entries:
        if not (isinstance(begin, int) and isinstance(end, int) and 0 <= begin <= end):
            raise ValueError("bad data_offsets")
        overlap |= begin < pos
        gap += max(0, begin - pos)
        pos = max(pos, end)
        bits = _ST_DTYPE_BITS.get(dtype)
        if bits is None:
            unknown.append(str(dtype))
            continue
        count = 1
        for d in shape:
            if not isinstance(d, int) or d < 0:
                raise ValueError("bad shape")
            count *= d
        if count * bits != (end - begin) * 8:
            wrong.append(name)
    if unknown:
        report.incomplete.append(f"{path.name}: tensor dtype(s) {', '.join(sorted(set(unknown)))} "
                                 "are not known to this localm, so their sizes were not checked")
    if wrong:
        report.findings.append(Finding(
            "safetensors-size-mismatch", SEVERITY_HIGH,
            f"{path.name}: {len(wrong)} tensor(s) take a different number of bytes than their "
            f"dtype and shape give, for example {wrong[0]!r}"))
    if gap:
        report.findings.append(Finding(
            "safetensors-unreferenced-data", SEVERITY_HIGH,
            f"{path.name}: {_fmt_bytes(gap)} between tensors belong to no tensor"))
    if overlap:
        report.findings.append(Finding(
            "safetensors-overlapping-tensors", SEVERITY_MEDIUM,
            f"{path.name}: two tensors overlap"))
    if pos > data_len:
        report.findings.append(Finding(
            "safetensors-truncated", SEVERITY_MEDIUM,
            f"{path.name} is {_fmt_bytes(pos - data_len)} shorter than its tensors "
            "(an incomplete download or a damaged file)"))


def _safe_global(module: str, name: str) -> bool:
    if (module, name) in _PICKLE_SAFE_GLOBALS:
        return True
    return module == "torch" and (name.endswith("Storage") or name in _TORCH_DTYPES)


def _ckpt_member(name: str) -> bool:
    inner = name.split("/", 1)[1] if "/" in name else name
    if inner in _CKPT_MEMBERS:
        return True
    head, _, tail = inner.partition("/")
    return head in ("data", "constants") and tail.isdigit()


def _stray_bytes(path: Path, infos: list, directory_start: int) -> int:
    """Bytes of the archive *path* before its central directory that belong to
    no member's header, data or data descriptor."""
    stray = pos = 0
    with open(path, "rb") as f:
        for info in sorted(infos, key=lambda i: i.header_offset):
            f.seek(info.header_offset)
            local = f.read(30)
            if len(local) != 30 or local[:4] != b"PK\x03\x04":
                raise zipfile.BadZipFile(f"no local header for {info.filename}")
            name_len, extra_len = struct.unpack("<HH", local[26:30])
            end = info.header_offset + 30 + name_len + extra_len + info.compress_size
            gap = info.header_offset - pos
            stray += max(0, gap)
            if info.flag_bits & 0x08:
                f.seek(end)
                descriptor = f.read(24)
                wide = info.file_size >= 0xFFFFFFFF or info.compress_size >= 0xFFFFFFFF
                length = (20 if wide else 12) + (4 if descriptor[:4] == b"PK\x07\x08" else 0)
                end += length
            pos = end
    return stray + max(0, directory_start - pos)


def scan_checkpoint(path: Path) -> ScanReport:
    """Check the PyTorch checkpoint *path* without unpickling it: every global
    its pickles name, the member names, and that no bytes sit outside them.
    Never raises for the file: one that cannot be read or parsed gives a report
    whose ``incomplete`` says why."""
    report = ScanReport(path=str(path))
    try:
        if not zipfile.is_zipfile(path):
            report.incomplete.append(
                f"{path.name} is not a zip-format PyTorch checkpoint (a legacy or damaged "
                "one), which this localm cannot check")
            return report
        with open_capped_zip(path) as zf:
            infos = zf.infolist()
            stray = _stray_bytes(path, infos, zf.start_dir)
            strangers = [i.filename for i in infos if not _ckpt_member(i.filename)]
            pickles = [i for i in infos if i.filename.endswith(".pkl")]
            names: set = set()
            for info in pickles:
                names |= pickle_globals(read_member_capped(zf, info, _PICKLE_MAX_BYTES),
                                        _PICKLE_MAX_OPS)
            end_of_archive = zf.start_dir
        with open(path, "rb") as f:
            size = path.stat().st_size
            f.seek(max(end_of_archive, size - 65557))
            tail = f.read()
            at = tail.rfind(b"PK\x05\x06")
            after = 0
            if at >= 0 and len(tail) >= at + 22:
                comment = struct.unpack("<H", tail[at + 20:at + 22])[0]
                after = len(tail) - (at + 22 + comment)
                stray += comment
        stray += max(0, after)
    except Exception as exc:  # noqa: BLE001 - reported as a check that could not run.
        report.incomplete.append(f"{path.name} could not be checked "
                                 f"({type(exc).__name__}: {exc})")
        return report
    if not pickles:
        report.incomplete.append(f"{path.name} holds no pickle, so it is not a checkpoint "
                                 "this localm knows")
    unsafe = sorted(f"{m}.{n}" for m, n in names if not _safe_global(m, n))
    runs = sorted(f"{m}.{n}" for m, n in names
                  if not _safe_global(m, n) and (m in _PICKLE_EXEC_MODULES
                                                 or m.split(".")[0] in _PICKLE_EXEC_MODULES))
    if runs:
        report.findings.append(Finding(
            "pickle-runs-code", SEVERITY_HIGH,
            f"{path.name}: unpickling it would call {', '.join(runs[:5])}"))
    elif unsafe:
        report.findings.append(Finding(
            "pickle-unknown-global", SEVERITY_MEDIUM,
            f"{path.name}: it refers to more than tensors and plain values "
            f"({', '.join(unsafe[:5])})"))
    if strangers:
        report.findings.append(Finding(
            "checkpoint-extra-files", SEVERITY_MEDIUM,
            f"{path.name}: the archive holds {len(strangers)} file(s) that are no part of a "
            f"checkpoint, for example {strangers[0]!r}"))
    if stray:
        report.findings.append(Finding(
            "checkpoint-unreferenced-data", SEVERITY_HIGH,
            f"{path.name}: {_fmt_bytes(stray)} of data sit outside the archive's members"))
    report.checked.append(f"{path.name}: {len(pickles)} pickle(s), {len(names)} global(s) "
                          "checked")
    return report
