# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity scan of the weight files that are not GGUF: safetensors, and
PyTorch pickle checkpoints.

A safetensors file is checked to account for every byte: its header, which
names each tensor's dtype, shape and byte range and nothing more, then those
ranges one after another, each the size its dtype and shape give, and nothing
after the last one.

A checkpoint is checked without unpickling it: every global its pickles name,
that the archive holds only the members a checkpoint has and its pickles use,
each of the size they declare, and that no bytes sit outside them."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

from .ckpt_tensors import PickleFacts, open_capped_zip, pickle_facts, read_member_capped
from .folder_code import listed
from .gguf import _fmt_bytes, _sniff_trailing
from .template_lint import SEVERITY_HIGH, SEVERITY_MEDIUM, Finding, ScanReport, from_file

SAFETENSORS_SUFFIXES = (".safetensors", ".sft")
PICKLE_SUFFIXES = (".pth", ".pt", ".ckpt")

# The largest header the safetensors library itself accepts.
_ST_MAX_HEADER = 100 * 1000 * 1000
_ST_MAX_METADATA = 4 * 1024 * 1024
_ST_MAX_NAME = 4096
# Tensor names are counted as text no loader needs past these: the name bytes of
# tensors that hold no data; the mean name length of the ones that do; and name
# bytes that are both over a floor and over 1% of the data.
_ST_MAX_EMPTY_NAMES = 8 * 1024
_ST_MEAN_NAME = 256
_ST_NAMES_FLOOR = 1024 * 1024
_ST_MAX_DIMS = 64
_ST_ENTRY_KEYS = frozenset({"dtype", "shape", "data_offsets"})
_ST_DTYPE_BITS = {
    "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "U8": 8, "I8": 8,
    "F8_E5M2": 8, "F8_E4M3": 8, "F8_E5M2FNUZ": 8, "F8_E4M3FNUZ": 8, "F8_E8M0": 8,
    "I16": 16, "U16": 16, "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32,
    "C64": 64, "F64": 64, "I64": 64, "U64": 64,
}

_PICKLE_MAX_BYTES = 256 * 1024 * 1024
_PICKLE_MAX_OPS = 50_000_000
# A checkpoint in torch's format before zip archives is several pickles in a row.
_LEGACY_PICKLES = 5
_TORCH_DTYPES = frozenset({
    "float16", "float32", "float64", "bfloat16", "int8", "uint8", "int16", "uint16",
    "int32", "uint32", "int64", "uint64", "bool", "complex32", "complex64", "complex128",
    "float8_e4m3fn", "float8_e5m2", "qint8", "quint8", "qint32"})
# The builtins protocol 2 writes for plain values, under either module name.
_PLAIN_BUILTINS = ("set", "frozenset", "complex", "bytearray", "slice", "range", "int",
                   "float", "bool", "str", "bytes", "list", "dict", "tuple")
# The globals torch.save and numpy write for tensors and plain values.
_PICKLE_SAFE_GLOBALS = frozenset(
    {("collections", "OrderedDict"), ("torch", "Size"), ("torch", "device"),
     ("torch", "Tensor"), ("torch.nn.parameter", "Parameter"),
     ("torch.storage", "UntypedStorage"), ("torch._tensor", "_rebuild_from_type_v2"),
     ("numpy", "dtype"), ("numpy", "ndarray"), ("_codecs", "encode")}
    | {("torch._utils", n) for n in (
        "_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_parameter",
        "_rebuild_parameter_with_state", "_rebuild_qtensor", "_rebuild_sparse_tensor",
        "_rebuild_meta_tensor_no_storage")}
    | {(m, n) for m in ("numpy.core.multiarray", "numpy._core.multiarray")
       for n in ("scalar", "_reconstruct")}
    | {(m, n) for m in ("builtins", "__builtin__") for n in _PLAIN_BUILTINS})
# Modules whose globals start programs, open files or connections, or import code.
_PICKLE_EXEC_MODULES = frozenset({
    "os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "builtins",
    "__builtin__", "importlib", "runpy", "code", "ctypes", "multiprocessing",
    "webbrowser", "pty", "pickle", "marshal", "operator", "functools", "torch.hub", "urllib",
    "requests", "http", "asyncio", "pip"})
# Globals that unpickle or run what they are given.
_PICKLE_LOADERS = frozenset({
    ("torch", "load"), ("torch.storage", "_load_from_bytes"), ("torch.serialization", "load"),
    ("torch.jit", "load"), ("torch.package", "PackageImporter"), ("numpy", "load"),
    ("pandas", "read_pickle"), ("pandas.io.pickle", "read_pickle"), ("joblib", "load")})
# Modules whose every function unpickles or compiles.
_PICKLE_LOADER_MODULES = frozenset({"dill", "cloudpickle", "torch.utils.cpp_extension",
                                    "numpy.f2py"})
_STORAGE_ITEM_BYTES = {
    "DoubleStorage": 8, "FloatStorage": 4, "HalfStorage": 2, "BFloat16Storage": 2,
    "LongStorage": 8, "IntStorage": 4, "ShortStorage": 2, "CharStorage": 1,
    "ByteStorage": 1, "BoolStorage": 1, "ComplexFloatStorage": 8,
    "ComplexDoubleStorage": 16, "UntypedStorage": 1, "QInt8Storage": 1,
    "QUInt8Storage": 1, "QInt32Storage": 4}
# Members torch.save writes beside the pickles and the tensor data: each a
# short line of text.
_CKPT_TEXT_MEMBERS = ("version", "byteorder", ".format_version", ".storage_alignment",
                      ".data/serialization_id")
_CKPT_TEXT_MAX = 128
# The pickles torch.save and torch.jit.save write.
_CKPT_PICKLES = ("data.pkl", "constants.pkl")
# Extra-field bytes a member may carry outside zip64 sizes and alignment padding.
_EXTRA_MAX = 64


def _no_duplicates(pairs: list) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key appears twice")
    return out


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
                header = json.loads(f.read(n).decode("utf-8"),
                                    object_pairs_hook=_no_duplicates)
                entries, extra = [], []
                for name, info in header.items():
                    if name == "__metadata__":
                        continue
                    begin, end = info["data_offsets"]
                    entries.append((begin, end, name, info["dtype"], info["shape"]))
                    if set(info) - _ST_ENTRY_KEYS or len(name) > _ST_MAX_NAME:
                        extra.append(name[:80])
                entries.sort()
                metadata = header.get("__metadata__") or {}
                held = sum(len(str(k)) + len(str(v)) for k, v in metadata.items())
                _check_st_entries(report, path, entries, size - 8 - n)
            except (UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError,
                    RecursionError) as exc:
                report.incomplete.append(f"{path.name}: the safetensors header could not be "
                                         f"parsed ({type(exc).__name__})")
                return report
            if held > _ST_MAX_METADATA:
                report.findings.append(Finding(
                    "safetensors-metadata-payload", SEVERITY_HIGH,
                    f"{path.name}: its metadata holds {_fmt_bytes(held)}; no loader needs it"))
            if extra:
                report.findings.append(Finding(
                    "safetensors-header-payload", SEVERITY_MEDIUM,
                    f"{path.name}: {len(extra)} tensor entr(ies) carry more than a dtype, "
                    f"shape and byte range, for example {from_file(extra[0], True)}"))
            _check_st_names(report, path, entries, size - 8 - n)
            data_end = 8 + n + max((e[1] for e in entries), default=0)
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


def _check_st_names(report: ScanReport, path: Path, entries: list, data_len: int) -> None:
    """Add to *report* a finding when the tensor names of *entries* hold more text than any
    model's names do (``_ST_MAX_EMPTY_NAMES``, ``_ST_MEAN_NAME``, ``_ST_NAMES_FLOOR``)."""
    total = sum(len(e[2]) for e in entries)
    empty = [e for e in entries if e[0] == e[1]]
    empty_bytes = sum(len(e[2]) for e in empty)
    held = len(entries) - len(empty)
    if (empty_bytes > _ST_MAX_EMPTY_NAMES or total - empty_bytes > _ST_MEAN_NAME * held + _ST_MAX_EMPTY_NAMES
            or (total > _ST_NAMES_FLOOR and total * 100 > data_len)):
        report.findings.append(Finding(
            "safetensors-name-payload", SEVERITY_HIGH,
            f"{path.name}: its tensor names hold {_fmt_bytes(total)} of text ({len(entries)} tensors, "
            f"{len(empty)} of them with no data), far more than a model's names need"))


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
        if len(shape) > _ST_MAX_DIMS:
            raise ValueError("too many dimensions")
        count = 1
        for d in shape:
            if not isinstance(d, int) or d < 0:
                raise ValueError("bad shape")
            count *= d
        if count * bits != (end - begin) * 8:
            wrong.append(name)
    if unknown:
        report.incomplete.append(f"{path.name}: tensor dtype(s) {listed(sorted(set(unknown)))} "
                                 "are not known to this localm, so their sizes were not checked")
    if wrong:
        report.findings.append(Finding(
            "safetensors-size-mismatch", SEVERITY_HIGH,
            f"{path.name}: {len(wrong)} tensor(s) take a different number of bytes than their "
            f"dtype and shape give, for example {from_file(wrong[0], True)}"))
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


def _inner_name(name: str) -> str:
    """A member name without the archive's top folder."""
    return name.split("/", 1)[1] if "/" in name else name


def _descriptor_length(f, info) -> int:
    """The length of the data descriptor at the position of *f* that repeats the
    sizes of *info*, or 0 when none does. Its size fields are 4 or 8 bytes and
    its signature is optional."""
    raw = f.read(24)
    signed = 4 if raw[:4] == b"PK\x07\x08" else 0
    for fmt, width in (("<QQ", 16), ("<II", 8)):
        at = signed + 4
        if len(raw) >= at + width and struct.unpack_from(fmt, raw, at) == (
                info.compress_size, info.file_size):
            return at + width
    return 0


def _spare_extra(extra: bytes) -> int:
    """Bytes of the extra field *extra* that hold neither zip64 sizes nor
    alignment padding."""
    spare = at = 0
    zip64_seen = False
    while at + 4 <= len(extra):
        ident, length = struct.unpack_from("<HH", extra, at)
        body = extra[at + 4:at + 4 + length]
        if ident == 0x0001 and not zip64_seen:
            # At most three 8-byte sizes and a 4-byte disk number.
            zip64_seen = True
            spare += max(0, len(body) - 28)
        elif body.strip(b"Z\x00"):
            spare += len(body)
        at += 4 + length
    return spare + len(extra[at:].strip(b"\x00"))


def _stray_bytes(path: Path, infos: list, directory_start: int) -> int:
    """Bytes of the archive *path* that belong to no member: gaps before the
    central directory, member comments, and extra fields that hold more than
    zip sizes and padding."""
    stray = pos = 0
    with open(path, "rb") as f:
        for info in sorted(infos, key=lambda i: i.header_offset):
            f.seek(info.header_offset)
            local = f.read(30)
            if len(local) != 30 or local[:4] != b"PK\x03\x04":
                raise zipfile.BadZipFile(f"no local header for {info.filename}")
            name_len, extra_len = struct.unpack("<HH", local[26:30])
            f.seek(name_len, 1)
            spare = _spare_extra(f.read(extra_len)) + _spare_extra(info.extra)
            if spare > _EXTRA_MAX:
                stray += spare
            stray += len(info.comment)
            stray += max(0, info.header_offset - pos)
            end = info.header_offset + 30 + name_len + extra_len + info.compress_size
            if info.flag_bits & 0x08:
                f.seek(end)
                end += _descriptor_length(f, info)
            pos = end
    return stray + max(0, directory_start - pos)


def _after_archive(path: Path, directory_start: int) -> int:
    """Bytes of the archive *path* after its end record, its comment included."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(max(directory_start, size - 65557))
        tail = f.read()
    at = tail.rfind(b"PK\x05\x06")
    if at < 0 or len(tail) < at + 22:
        return 0
    return len(tail) - (at + 22)


def _safe_global(module: str, name: str) -> bool:
    if (module, name) in _PICKLE_SAFE_GLOBALS:
        return True
    return module == "torch" and (name.endswith("Storage") or name in _TORCH_DTYPES)


def _runs_code(module: str) -> bool:
    """Whether *module*, or a package it lies in, is in ``_PICKLE_EXEC_MODULES``."""
    parts = module.split(".")
    return any(".".join(parts[:i]) in _PICKLE_EXEC_MODULES for i in range(1, len(parts) + 1))


def _report_globals(report: ScanReport, path: Path, names: set) -> None:
    unsafe = sorted((m, n) for m, n in names if not _safe_global(m, n))
    runs = [f"{m}.{n}" for m, n in unsafe
            if _runs_code(m) or (m, n) in _PICKLE_LOADERS or m in _PICKLE_LOADER_MODULES]
    if runs:
        report.findings.append(Finding(
            "pickle-runs-code", SEVERITY_HIGH,
            f"{path.name}: unpickling it would call {', '.join(from_file(run, True) for run in runs[:5])}"))
    elif unsafe:
        report.findings.append(Finding(
            "pickle-unknown-global", SEVERITY_MEDIUM,
            f"{path.name}: it refers to more than tensors and plain values "
            f"({', '.join(from_file(f'{m}.{n}', True) for m, n in unsafe[:5])})"))


def _scan_legacy(report: ScanReport, path: Path) -> None:
    """A checkpoint that is not a zip archive: list what its pickles name. Its
    tensor data is not checked, so the report is never clean."""
    with open(path, "rb") as f:
        data = f.read(_PICKLE_MAX_BYTES)
    names: set = set()
    for _ in range(_LEGACY_PICKLES):
        facts = pickle_facts(data, _PICKLE_MAX_OPS)
        names |= facts.globals
        if facts.end is None:
            break
        data = data[facts.end:]
    _report_globals(report, path, names)
    report.incomplete.append(
        f"{path.name} is not a zip-format PyTorch checkpoint (a legacy or damaged one), so "
        "only the names its pickles refer to were checked")


def _check_members(report: ScanReport, path: Path, zf, infos: list, facts: dict) -> None:
    """Add to *report* each member that is no part of a checkpoint, and each
    whose size or text is not what a checkpoint declares. *facts* maps the name
    of each of the archive's pickles, without its folder, to what it refers to:
    the storages ``data.pkl`` names are the members of ``data/``, those of
    ``constants.pkl`` the members of ``constants/``."""
    strangers, wrong = [], []
    for info in infos:
        inner = _inner_name(info.filename)
        head, _, tail = inner.partition("/")
        if inner in _CKPT_PICKLES:
            continue
        if inner in _CKPT_TEXT_MEMBERS:
            if info.file_size > _CKPT_TEXT_MAX:
                wrong.append(info.filename)
            else:
                text = read_member_capped(zf, info, _CKPT_TEXT_MAX)
                if not (text.isascii() and text.decode("ascii").strip().isprintable()):
                    wrong.append(info.filename)
        elif (head + ".pkl") in facts and tail in facts[head + ".pkl"].storages:
            kind, count = facts[head + ".pkl"].storages[tail]
            item = _STORAGE_ITEM_BYTES.get(kind)
            if item is not None and count is not None and info.file_size != item * count:
                wrong.append(info.filename)
        else:
            strangers.append(info.filename)
    if strangers:
        report.findings.append(Finding(
            "checkpoint-extra-files", SEVERITY_MEDIUM,
            f"{path.name}: the archive holds {len(strangers)} file(s) its pickles do not use "
            f"and no checkpoint has, for example {from_file(strangers[0], True)}"))
    if wrong:
        report.findings.append(Finding(
            "checkpoint-member-payload", SEVERITY_HIGH,
            f"{path.name}: {len(wrong)} member(s) hold something other than what the "
            f"checkpoint declares, for example {from_file(wrong[0], True)}"))


def scan_checkpoint(path: Path) -> ScanReport:
    """Check the PyTorch checkpoint *path* without unpickling it: every global
    its pickles name, that its members are those a checkpoint has, of the
    declared sizes, and that no bytes sit outside them. Never raises for the
    file: one that cannot be read or parsed gives a report whose ``incomplete``
    says why."""
    report = ScanReport(path=str(path))
    facts: dict[str, PickleFacts] = {}
    try:
        if not zipfile.is_zipfile(path):
            _scan_legacy(report, path)
            return report
        with open_capped_zip(path) as zf:
            infos = zf.infolist()
            pickles = [i for i in infos if i.filename.endswith(".pkl")]
            names: set = set()
            for info in pickles:
                try:
                    data = read_member_capped(zf, info, _PICKLE_MAX_BYTES)
                except Exception as exc:  # noqa: BLE001 - the other pickles are still read.
                    report.incomplete.append(f"{path.name}: {from_file(info.filename)} could not be "
                                             f"read ({type(exc).__name__}: {exc})")
                    continue
                fact = pickle_facts(data, _PICKLE_MAX_OPS)
                facts[_inner_name(info.filename)] = fact
                names |= fact.globals
                if fact.error is not None:
                    report.incomplete.append(f"{path.name}: {from_file(info.filename)} could not be read "
                                             f"to its end ({fact.error})")
                elif fact.end is not None and fact.end < len(data):
                    report.findings.append(Finding(
                        "pickle-trailing-data", SEVERITY_HIGH,
                        f"{path.name}: {_fmt_bytes(len(data) - fact.end)} of data follow the "
                        f"end of {from_file(info.filename)}"))
            _report_globals(report, path, names)
            stray = _stray_bytes(path, infos, zf.start_dir) + _after_archive(path, zf.start_dir)
            _check_members(report, path, zf, infos, facts)
    except Exception as exc:  # noqa: BLE001 - reported as a check that could not run.
        report.incomplete.append(f"{path.name} could not be checked "
                                 f"({type(exc).__name__}: {exc})")
        return report
    if not pickles:
        report.incomplete.append(f"{path.name} holds no pickle, so it is not a checkpoint "
                                 "this localm knows")
    if stray:
        report.findings.append(Finding(
            "checkpoint-unreferenced-data", SEVERITY_HIGH,
            f"{path.name}: {_fmt_bytes(stray)} of data sit outside the archive's members"))
    report.checked.append(f"{path.name}: {len(pickles)} pickle(s), {len(names)} global(s) "
                          "checked")
    return report
