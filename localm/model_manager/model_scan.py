# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity scan of registered models: hidden data in a GGUF, safetensors or
PyTorch checkpoint file, and a poisoned chat template in a GGUF or a Hugging
Face model folder.

``scan_model_path`` scans one model; ``scan_registered`` scans registry entries
and stores each result on the entry (``integrity``) together with the file
stamps it was computed from; ``stored_result`` returns a stored result only
while those stamps still match. ``acknowledge`` records the user's choice to
keep a model with findings as it is (``integrity_ack``); ``acknowledgement``
returns it only while the files and the findings are the ones acknowledged.
``print_report`` shows a result on the console.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import struct
import time
from datetime import datetime, UTC
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..debuglog import logger
from . import folder_code
from .gguf import (PRISMML_TYPES, _fmt_bytes, _starts_with_gguf_magic, scan_gguf,
                   split_gguf_parts)
from .gguf_dead_bytes import NO_RULE
from .template_lint import (CLEAN_HOLDS_FROM, LINT_MAX_TEMPLATES, SCANNER_VERSION, SEVERITY_HIGH, SEVERITY_MEDIUM,
                            SKIP_BAD_LLAMA, SKIP_FORMAT, SKIP_NO_LLAMA, SKIP_NO_TRANSFORMERS,
                            SKIP_OLD_LLAMA, SKIP_OLD_TRANSFORMERS, SKIP_UNUSED,
                            VERDICT_CLEAN, VERDICT_FINDINGS, VERDICT_INCOMPLETE,
                            VERDICT_PARTIAL, Finding, ScanReport, exception_reason, lint_all_into, from_file, readable)
from .weight_scan import (PICKLE_SUFFIXES, SAFETENSORS_SUFFIXES, scan_checkpoint,
                          scan_safetensors)

INTEGRITY_KEY = "integrity"
ACK_KEY = "integrity_ack"

# The verdict of a record written before a scan starts; it stays when the scan
# is interrupted.
VERDICT_PENDING = "pending"
_VERDICTS = frozenset({VERDICT_CLEAN, VERDICT_FINDINGS, VERDICT_INCOMPLETE,
                       VERDICT_PARTIAL, VERDICT_PENDING})

# The findings a loader's answer makes, and the ``skipped`` codes for a loader that gave none.
_LOADER_FINDINGS = frozenset({"gguf-unread-tensors", "hf-unread-tensors"})
_LOADER_NOT_ASKED = frozenset({SKIP_NO_LLAMA, SKIP_BAD_LLAMA, SKIP_OLD_LLAMA, SKIP_OLD_TRANSFORMERS,
                               SKIP_NO_TRANSFORMERS})

# States of a stored record (``integrity_state``).
STATE_FRESH = "fresh"
STATE_PENDING = "pending"
STATE_STALE = "stale"
STATE_MISSING = "missing"
STATE_UNREADABLE = "unreadable"

# Hugging Face folder files that can carry a chat template.
_HF_TEMPLATE_FILES = ("tokenizer_config.json", "chat_template.jinja", "chat_template.json",
                      "processor_config.json")
# Largest template file read from a Hugging Face folder.
_HF_TEMPLATE_MAX_BYTES = 8 * 1024 * 1024
_STORED_FINDINGS = 20


def _gguf_parts(path: Path) -> list[Path]:
    parts = split_gguf_parts(path.name)
    return [path.parent / p for p in parts] if parts else [path]


def _weight_kind(path: Path) -> Optional[str]:
    """``gguf``, ``safetensors`` or ``checkpoint`` for a weight file the scan
    checks, else None. A ``.bin`` is a ``checkpoint`` when its name is one the
    model libraries give pickled weights, or its first bytes are a zip archive's
    or a pickle's. A file of another name is ``gguf`` when its first bytes say
    so."""
    kind = _named_kind(path)
    if kind is None and path.is_file() and _starts_with_gguf_magic(path):
        return "gguf"
    return kind


def _named_kind(path: Path) -> Optional[str]:
    """:func:`_weight_kind` from the file's name alone, except a ``.bin`` of
    another name, whose first bytes are read."""
    suffix = path.suffix.lower()
    if suffix in SAFETENSORS_SUFFIXES:
        return "safetensors"
    if suffix in PICKLE_SUFFIXES or (suffix == ".bin" and _pickled_bin(path)):
        return "checkpoint"
    return "gguf" if suffix == ".gguf" else None


_PICKLED_BIN_NAMES = ("pytorch_model", "adapter_model", "diffusion_pytorch_model")


def _pickled_bin(path: Path) -> bool:
    if path.name.lower().startswith(_PICKLED_BIN_NAMES):
        return True
    try:
        with open(path, "rb") as f:
            head = f.read(4)
    except OSError:
        return False
    return head == b"PK\x03\x04" or (head[:1] == b"\x80" and head[1:2] in (b"\x02", b"\x03",
                                                                          b"\x04", b"\x05"))


def _indexed_files(folder: Path) -> set:
    """The files the ``*.index.json`` weight maps under *folder* name, resolved."""
    named: set = set()
    for index in folder.rglob("*.index.json"):
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            named.update((index.parent / str(n)).resolve() for n in weight_map.values())
        except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError,
                RecursionError):
            continue  # _missing_shards reports an index that cannot be read.
    return named


def _loaded_by_name(path: Path) -> bool:
    """Whether a model library opens the pickled file *path* because of its name: weights
    (``_PICKLED_BIN_NAMES`` with ``.bin``), a language adapter (``adapter.<language>.bin``) or a
    speaker table (``spk_dict.pt``)."""
    name = path.name.lower()
    if name == "spk_dict.pt":
        return True
    return path.suffix.lower() == ".bin" and name.startswith((*_PICKLED_BIN_NAMES, "adapter."))


def _split_weights(folder: Path) -> tuple[list[Path], list[Path]]:
    """``(checked, unread)`` weight files under *folder*, each in a stable order.

    A pickled file is checked when a model library opens it by name (``_loaded_by_name``) or
    a weight index names it. Every other pickled file beside such weights (a trainer's arguments and optimizer state) is
    ``unread``. A folder with no weights of another kind has its pickled files checked."""
    found = sorted(p for p in folder.rglob("*") if p.is_file() and _named_kind(p))
    indexed = _indexed_files(folder)

    def _read(p: Path) -> bool:
        return _named_kind(p) != "checkpoint" or p.resolve() in indexed or _loaded_by_name(p)

    checked = [p for p in found if _read(p)]
    if not checked:
        return found, []
    return checked, [p for p in found if not _read(p)]


# The safetensors names a model library opens without a weight index.
_OPENED_SAFETENSORS = ("model.safetensors", "adapter_model.safetensors", "diffusion_pytorch_model.safetensors")


def _unused_safetensors(folder: Path, weights: list[Path]) -> list[Path]:
    """The safetensors files of *weights* that no loader opens: those beside, in the same
    directory, a file a weight index names or one of ``_OPENED_SAFETENSORS``, and being
    neither. A directory with neither has none."""
    indexed = _indexed_files(folder)
    directories: dict = {}
    for p in weights:
        if p.suffix.lower() in SAFETENSORS_SUFFIXES:
            directories.setdefault(p.parent, []).append(p)
    unused: list = []
    for files in directories.values():
        opened = [p for p in files if p.name.lower() in _OPENED_SAFETENSORS or p.resolve() in indexed]
        if opened:
            unused += [p for p in files if p not in opened]
    return unused


def _folder_weights(folder: Path) -> list[Path]:
    """Every weight file the scan checks under *folder*, in a stable order."""
    return _split_weights(folder)[0]


def scannable(path: Path) -> bool:
    """True when *path* is a model the scan covers: a GGUF, safetensors or
    checkpoint file, or a folder that holds one or a Hugging Face template
    file."""
    try:
        if path.is_dir():
            return (any((path / n).is_file() for n in _HF_TEMPLATE_FILES)
                    or bool(_folder_weights(path)))
        return path.is_file() and _weight_kind(path) is not None
    except OSError:
        return False


def _hf_templates(folder: Path, report: ScanReport) -> list[tuple[str, str]]:
    out: list = []
    for name in _HF_TEMPLATE_FILES:
        p = folder / name
        if not p.is_file():
            continue
        try:
            if p.stat().st_size > _HF_TEMPLATE_MAX_BYTES:
                report.incomplete.append(f"{name} is larger than "
                                         f"{_HF_TEMPLATE_MAX_BYTES // (1024 * 1024)} MiB and "
                                         "was not read")
                continue
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            report.incomplete.append(f"{name} could not be read ({exception_reason(exc)})")
            continue
        if name.endswith(".jinja"):
            out.append((name, text))
            continue
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as exc:
            report.incomplete.append(f"{name} is not valid JSON ({exc})")
            continue
        tmpl = data.get("chat_template") if isinstance(data, dict) else None
        if isinstance(tmpl, str):
            out.append((f"{name} chat_template", tmpl))
        elif isinstance(tmpl, list):
            for item in tmpl:
                if isinstance(item, dict) and isinstance(item.get("template"), str):
                    out.append((f"{name} chat_template[{item.get('name', '?')}]",
                                item["template"]))
    extra = sorted(folder.glob("additional_chat_templates/*.jinja"))
    room = max(0, LINT_MAX_TEMPLATES - len(out))
    if len(extra) > room:
        report.incomplete.append(
            f"{len(extra) - room} file(s) in additional_chat_templates were not read: at most "
            f"{LINT_MAX_TEMPLATES} chat templates are checked per model")
    for p in extra[:room]:
        try:
            if p.stat().st_size > _HF_TEMPLATE_MAX_BYTES:
                report.incomplete.append(f"additional_chat_templates/{p.name} is larger than "
                                         f"{_HF_TEMPLATE_MAX_BYTES // (1024 * 1024)} MiB and "
                                         "was not read")
                continue
            out.append((f"additional_chat_templates/{p.name}", p.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError) as exc:
            report.incomplete.append(f"{p.name} could not be read ({exception_reason(exc)})")
    return out


def _trust_setting() -> bool:
    """The ``hf_trust_remote_code`` setting; False when it cannot be read."""
    try:
        from localm.config import load_config
        return bool(load_config().get("hf_trust_remote_code", False))
    except Exception as exc:  # noqa: BLE001 - an unreadable setting counts as off.
        logger.debug("scan: could not read hf_trust_remote_code, assuming off: %s", exc)
        return False


def _scan_folder_code(folder: Path, report: ScanReport, unread: tuple = ()) -> None:
    """Add to *report* what *folder* carries that can run as code, read without
    running anything. Code that will run when the model loads is a finding; code
    localm will not run is listed in ``checked``."""
    found = folder_code.inspect_folder(folder)
    for name in found.unreadable:
        report.incomplete.append(f"{name} could not be read for the code check")
    trust = _trust_setting()
    native = found.model_type in folder_code.NATIVE_TYPES
    runs = trust and (found.custom_generate or (bool(found.auto_map_files) and not native))
    if found.ships_code:
        names = found.code_files or found.auto_map_files or [folder_code.CUSTOM_GENERATE_DIR]
        what = folder_code.listed(names)
        if runs:
            report.findings.append(Finding(
                "hf-bundled-code", SEVERITY_MEDIUM,
                f"this folder ships code ({what}) and it runs when the model loads, because "
                "'Allow model-bundled custom code' is on"))
        else:
            reason = (("localm's own classes are used for this model type"
                       if found.model_type in folder_code.LOCALM_OWN_TYPES
                       else "transformers' own classes are used for this model type") if native
                      else "'Allow model-bundled custom code' is off")
            report.checked.append(f"code in the folder, not run ({reason}): {what}")
    if found.calls:
        shown = folder_code.listed(found.calls)
        if runs:
            report.findings.append(Finding(
                "hf-bundled-code-calls", SEVERITY_MEDIUM,
                f"the code that runs on load starts programs, opens connections, loads native "
                f"code or runs text as code, or holds a large embedded string: {shown}"))
        else:
            report.checked.append(f"calls in the folder's code that would matter if it ran: {shown}")
    if found.adapter_base:
        report.checked.append(f"adapter: transformers fetches its base model {from_file(found.adapter_base, True)} "
                              "from the Hugging Face Hub when it is not a local folder")
    unloaded = [*found.unloaded_files, *(p.relative_to(folder).as_posix() for p in unread)]
    if unloaded:
        report.checked.append("files localm never loads and did not check: "
                              + folder_code.listed(unloaded))
    if not (found.ships_code or found.adapter_base or unloaded):
        report.checked.append("folder code: none found")


# The most missing files of a series a scan names.
_MOST_MISSING = 20
_NUMBERED = re.compile(r"(.+)-(\d{1,5})-of-(\d{1,5})\.safetensors")


def _missing_parts_of_a_series(folder: Path, report: ScanReport) -> bool:
    """Add to *report* each file of a ``name-00001-of-00003.safetensors`` series under *folder*
    that is not there while another one is. Returns whether none is missing."""
    series: dict = {}
    for path in folder.rglob("*.safetensors"):
        if (match := _NUMBERED.fullmatch(path.name)) is not None:
            series.setdefault((path.parent, match[1], len(match[2]), match[3]), set()).add(int(match[2]))
    missing = list(islice(
        (f"{stem}-{n:0{width}d}-of-{total}.safetensors"
         for (_parent, stem, width, total), have in sorted(series.items())
         for n in range(1, int(total) + 1) if n not in have), _MOST_MISSING))
    if missing:
        report.incomplete.append(f"weight files are missing: {folder_code.listed(missing)}")
    return not missing


def _holds(folder: Path, indexed: list) -> bool:
    """Whether the weight files in *folder* hold the layers the tensor names *indexed* name
    (:func:`.exl_layout.covers`). False when a header cannot be read."""
    from . import exl_layout
    try:
        present = exl_layout.tensor_names(folder)
    except ValueError:
        return False
    return bool(present) and exl_layout.covers(present, indexed)


def _missing_shards(folder: Path, report: ScanReport) -> None:
    """Add to *report* each weight file a ``*.index.json`` under *folder* names
    that is not there. ExLlama reads the weight files an EXL folder holds: there, each numbered
    series of files is checked, and an index none of whose files exists is not read when the
    folder holds weight files and no series lacks one."""
    from . import exl_layout, unread_tensors
    exl = (any(folder.rglob("*.safetensors"))
           and unread_tensors.quantization_method(folder) in exl_layout.METHODS)
    complete = exl and _missing_parts_of_a_series(folder, report)
    for index in sorted(folder.rglob("*.index.json")):
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            names = sorted(set(weight_map.values()))
            indexed = list(weight_map)
            missing = [n for n in names if not (index.parent / n).is_file()]
        except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError,
                RecursionError) as exc:
            report.incomplete.append(f"{index.name} could not be read ({type(exc).__name__})")
            continue
        if complete and missing and len(missing) == len(names) and _holds(index.parent, indexed):
            continue
        if missing:
            report.incomplete.append(f"weight files named by {index.name} are missing: {folder_code.listed(missing)}")


def _check_unread_tensors(first_part: Path, report: ScanReport) -> None:
    """Add to *report* what llama.cpp says about tensors the GGUF model starting at
    *first_part* holds that it does not read. A projector, an adapter and a file of an
    architecture llama.cpp does not load are named as not judged. A file that already failed
    a check of the header or the data, or could not be read, is never handed to llama.cpp."""
    from .gguf import _gguf_capability_probe, _gguf_scan_layout
    from . import unread_tensors
    if report.findings or report.incomplete:
        report.skip(SKIP_UNUSED, f"{first_part.name}: llama.cpp was not asked about this file, because it "
                    "already failed the checks above")
        return
    meta = _gguf_capability_probe(first_part)
    arch, kind = meta.get("architecture"), meta.get("general_type")
    if arch == "clip" or kind in ("mmproj", "adapter"):
        what = ("a projector (it lets a language model see or hear)" if arch == "clip" or kind == "mmproj"
                else "an adapter (it changes how another model answers)")
        report.skip(SKIP_UNUSED, f"{first_part.name} is {what}; {unread_tensors.CANNOT_TELL}")
        return
    try:
        with open(first_part, "rb") as f:
            tensors = _gguf_scan_layout(f).tensors
        names = [t.name for t in tensors]
    except (OSError, ValueError, struct.error, UnicodeDecodeError, OverflowError):
        tensors, names = (), []
    from . import gguf_repack
    prismml = {t.ggml_type for t in tensors if t.ggml_type in PRISMML_TYPES}
    if any(not gguf_repack.runtime_reads_type(t) for t in prismml):
        report.skip(SKIP_UNUSED, f"{first_part.name}: this file holds PrismML tensor types, which llama.cpp reads "
                    "only after localm converts them, so the tensors it uses are not compared "
                    "with the file's")
        return
    from .gguf import gguf_other_loader
    other = gguf_other_loader(arch) if meta.get("complete") else None
    if other is not None:
        report.skip(SKIP_UNUSED, f"{first_part.name} {other}; {unread_tensors.CANNOT_TELL}")
        return
    from . import gguf_scale_repair
    repaired = gguf_scale_repair.existing_repaired_copy(first_part)
    ask = first_part if repaired is None else repaired.path
    if repaired is not None:
        names = _tensor_names(ask)
    unread_tensors.check_gguf(ask, names, arch, report, Finding, SEVERITY_MEDIUM, label=first_part.name)


def _check_unused(path: Path, parts: list, report: ScanReport) -> None:
    """Add to *report* what can be said about weights nothing uses in the model at *path*, whose
    weight files are *parts*: the answer of its loader, or that none can be asked. Reads headers
    only. Does nothing for a folder or single weight file with findings or an unfinished check."""
    from . import unread_tensors
    if path.is_file() and _weight_kind(path) == "gguf":
        if parts and parts[0].is_file():
            _check_unread_tensors(parts[0], report)
        return
    if report.findings or report.incomplete or not any(p.is_file() for p in parts):
        return
    if not path.is_dir():
        report.skip(SKIP_UNUSED, f"{path.name} is a single weight file; {unread_tensors.CANNOT_TELL}")
        return
    _check_unread_weights(path, report)
    for part in parts:
        if _weight_kind(part) == "gguf":
            report.skip(SKIP_UNUSED, f"{part.relative_to(path).as_posix()} is a GGUF file inside a model folder; "
                        f"{unread_tensors.CANNOT_TELL}")


def _tensor_names(path: Path) -> list:
    """The tensor names in the header of the GGUF file *path*; none when it cannot be read."""
    from .gguf import _gguf_scan_layout
    try:
        with open(path, "rb") as f:
            return [t.name for t in _gguf_scan_layout(f).tensors]
    except (OSError, ValueError, struct.error, UnicodeDecodeError, OverflowError):
        return []


def _check_unread_weights(folder: Path, report: ScanReport) -> None:
    """Add to *report* what transformers says about weights in the model *folder* that its
    model class does not read. A folder whose own code would have to run to say is named as
    not judged."""
    from . import unread_tensors
    found = folder_code.inspect_folder(folder)
    native = found.model_type in folder_code.NATIVE_TYPES or (
        not _trust_setting() and folder_code.has_transformers_support(folder))
    unread_tensors.check_hf_folder(folder, bool(found.auto_map_files) and not native, report, Finding,
                                   SEVERITY_MEDIUM)


def _scan_file(path: Path, progress) -> ScanReport:
    kind = _weight_kind(path)
    if kind == "safetensors":
        return scan_safetensors(path)
    if kind == "checkpoint":
        return scan_checkpoint(path)
    return scan_gguf(path, progress=progress)


def scan_model_path(path: Path, progress=None) -> ScanReport:
    """Scan the model at *path*: every part of a GGUF model (a split model's
    other parts are found beside it), a safetensors or checkpoint file, or a
    folder's weight files and chat templates.

    *progress*, if given, is called as ``(bytes_done, bytes_total)`` over the
    sizes of the files scanned.

    Never raises for the model: one the scan does not cover gives a report whose
    ``incomplete`` says so."""
    path = Path(path)
    report = ScanReport(path=str(path))
    try:
        if path.is_dir():
            linted = lint_all_into(report, _hf_templates(path, report))
            report.checked.append(f"chat templates linted: {linted}")
            _missing_shards(path, report)
            parts, unread = _split_weights(path)
            _scan_folder_code(path, report, tuple(unread))
            if spare := _unused_safetensors(path, parts):
                report.checked.append(
                    "safetensors files localm does not load (their file layout was checked, their weights "
                    "are not used): " + folder_code.listed(
                        [f"{p.relative_to(path).as_posix()} ({_fmt_bytes(p.stat().st_size)})" for p in spare]))
        elif _weight_kind(path) == "gguf":
            parts = _gguf_parts(path)
        else:
            parts = [path]
        sizes = [p.stat().st_size if p.is_file() else 0 for p in parts]
        total = sum(sizes)
        before = 0
        for part, size in zip(parts, sizes, strict=True):
            if not part.is_file():
                report.incomplete.append(f"split part {part.name} is missing")
                continue

            def _step(done: int, of: int, before=before, size=size) -> None:
                if progress is not None:
                    progress(before + (size * done // of if of else size), total)

            report.merge(_scan_file(part, _step))
            before += size
            if progress is not None:
                progress(before, total)
        _check_unused(path, parts, report)
    except OSError as exc:
        report.incomplete.append(f"the model could not be read ({exception_reason(exc)})")
    return report


def file_stamp(path: Path) -> Optional[list]:
    """What a scan of *path* records to tell later whether what it read has
    changed: ``[[name, size, mtime_ns], ...]`` of the files it reads and, for a
    folder model, ``[folder + "/", 0, mtime_ns]`` of the folder and each folder
    in it, whose time moves when a file is added or removed. None when one
    cannot be stat'ed. It lists a folder, so it is taken by a scan only;
    :func:`stamp_current` checks a stamp without listing anything."""
    path = Path(path)
    try:
        if not path.is_dir():
            files = _gguf_parts(path)
            return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files]
        files = [path / n for n in _HF_TEMPLATE_FILES if (path / n).is_file()]
        files += sorted(path.glob("additional_chat_templates/*.jinja"))
        files += _folder_weights(path)
        files += [path / name for name in folder_code.stamp_names(path)
                  if (path / name) not in files]
        out = []
        for p in files:
            st = p.stat()
            out.append([p.relative_to(path).as_posix(), st.st_size, st.st_mtime_ns])
        folders = [path, *sorted(p for p in path.rglob("*") if p.is_dir())]
        for d in folders:
            name = "" if d == path else d.relative_to(path).as_posix()
            out.append([name + "/", 0, d.stat().st_mtime_ns])
        return out
    except OSError:
        return None


def stamp_current(path: Path, stamp) -> bool:
    """Whether what :func:`file_stamp` recorded in *stamp* for the model at
    *path* is still so. Stats the recorded names only; lists and opens nothing."""
    path = Path(path)
    if not isinstance(stamp, list) or not stamp:
        return False
    try:
        root = path if path.is_dir() else path.parent
        for name, size, mtime in stamp:
            st = (root / name.rstrip("/")).stat()
            if st.st_mtime_ns != mtime or (not name.endswith("/") and st.st_size != size):
                return False
    except (OSError, TypeError, ValueError):
        return False
    return True


def result_record(report: ScanReport, stamp: Optional[list]) -> dict:
    """The dict stored on a registry entry for *report*, whose findings it puts in order: the worst first."""
    report.findings.sort(key=lambda f: f.severity != SEVERITY_HIGH)
    return _for_people({
        "scanner": SCANNER_VERSION,
        "exl_view": True,
        "hf_trust": _trust_setting(),
        "verdict": report.verdict,
        "severity": report.severity,
        "stamp": stamp,
        "scanned_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "findings": [{"code": f.code, "severity": f.severity, "message": f.message}
                     for f in report.findings[:_STORED_FINDINGS]],
        "finding_count": len(report.findings),
        "codes": sorted({f.code for f in report.findings}),
        "incomplete": list(report.incomplete),
        "not_judged": list(report.not_judged),
        "skipped": list(report.skipped),
        "loader": report.loader,
    })


def _for_people(rec: dict) -> dict:
    """The valid record *rec* with every line ``readable`` and the worst findings first."""
    return {**rec, "findings": sorted(({**f, "message": readable(f["message"])} for f in rec["findings"]),
                                      key=lambda f: f.get("severity") != SEVERITY_HIGH),
            **{part: [readable(line) for line in rec[part]] for part in ("incomplete", "not_judged") if part in rec}}


def pending_record(stamp: Optional[list]) -> dict:
    """The record stored on an entry while its scan runs."""
    return {"scanner": SCANNER_VERSION, "verdict": VERDICT_PENDING, "severity": None,
            "stamp": stamp,
            "scanned_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "findings": [], "finding_count": 0, "codes": [], "incomplete": [], "not_judged": [],
            "skipped": []}


def _str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _record_valid(rec) -> bool:
    """True when *rec* has the shape ``result_record`` writes and its parts
    agree with its verdict: ``clean`` and ``pending`` carry no findings, notes
    or severity and a count of 0; ``findings`` carries at least one stored
    finding, a severity, and a count that equals the stored findings or, when
    the stored list was cut at its maximum, exceeds them; ``incomplete`` carries
    a note, with no findings; ``partial`` carries a ``not_judged`` note, with no
    findings and no ``incomplete`` note. ``skipped``, absent in a record of an older
    localm, has one code for each ``not_judged`` note."""
    verdict = rec.get("verdict") if isinstance(rec, dict) else None
    if not isinstance(verdict, str) or verdict not in _VERDICTS:
        return False
    findings = rec.get("findings")
    if not isinstance(findings, list) or not all(
            isinstance(f, dict) and isinstance(f.get("message"), str)
            and isinstance(f.get("code"), str) for f in findings):
        return False
    stamp = rec.get("stamp")
    count = rec.get("finding_count")
    severity = rec.get("severity")
    if not (_str_list(rec.get("incomplete")) and _str_list(rec.get("codes"))
            and _str_list(rec.get("not_judged", []))
            and ("skipped" not in rec or _str_list(rec["skipped"])
                 and len(rec["skipped"]) == len(rec.get("not_judged", [])))
            and isinstance(rec.get("loader"), (str, type(None)))
            and isinstance(count, int) and not isinstance(count, bool)
            and severity in (None, SEVERITY_HIGH, SEVERITY_MEDIUM)
            and (stamp is None or isinstance(stamp, list))):
        return False
    incomplete = rec["incomplete"]
    if verdict == VERDICT_FINDINGS:
        cut = len(findings) == _STORED_FINDINGS and count > len(findings)
        return bool(findings) and severity is not None and (count == len(findings) or cut)
    if findings or count != 0 or severity is not None:
        return False
    if verdict == VERDICT_INCOMPLETE:
        return bool(incomplete)
    if verdict == VERDICT_PARTIAL:
        return bool(rec.get("not_judged")) and not incomplete
    if verdict == VERDICT_CLEAN:
        return not incomplete and not rec.get("not_judged")
    return not incomplete


def _loader_now(recorded: Optional[str]) -> Optional[str]:
    """The identity of the loader whose answer the stored record *recorded* holds, as it is now;
    None when the record holds no loader answer."""
    if not isinstance(recorded, str):
        return None
    from . import unread_tensors
    try:
        if not recorded.startswith("transformers"):
            return unread_tensors.loader_identity()
        return unread_tensors.transformers_identity()
    except Exception as exc:  # noqa: BLE001 - a runtime that cannot be read makes the record old.
        logger.debug("scan: could not read the loader identity: %s", exc)
        return "unreadable"


def _keeps_a_problem(rec: dict, path: Optional[Path]) -> bool:
    """Whether *rec* reports findings or an unfinished check of files that are still as it saw
    them. Such a record stays shown until a new scan replaces it."""
    return (_record_valid(rec) and rec["verdict"] in (VERDICT_FINDINGS, VERDICT_INCOMPLETE)
            and (path is None or stamp_current(path, rec.get("stamp"))))


# (folder, stamp of a record) -> whether the folder is an EXL one, looked at once per process.
_EXL_FOLDERS: dict = {}


def _is_exl_folder(path: Path, stamp) -> bool:
    """Whether *path* is an EXL2 or EXL3 model folder. The folder is read once per process
    for each *stamp* of a record about it; later calls open nothing."""
    from . import exl_layout, unread_tensors
    key = (str(path), repr(stamp))
    if key not in _EXL_FOLDERS:
        _EXL_FOLDERS[key] = (path.is_dir()
                             and unread_tensors.quantization_method(path) in exl_layout.METHODS)
    return _EXL_FOLDERS[key]


def _judged_by_plain_names(rec: dict, path: Path) -> bool:
    """Whether *rec*, written without ``exl_view``, reports about an EXL2 or EXL3 folder
    *path* only what a check that did not know how those store their weights says:
    ``hf-unread-tensors`` findings, files an index names that are missing, or a model
    transformers could not build."""
    findings, incomplete = rec.get("findings"), rec.get("incomplete")
    if rec.get("exl_view") or not isinstance(findings, list) or not isinstance(incomplete, list):
        return False
    if not (findings or incomplete):
        return False
    if not all(isinstance(f, dict) and f.get("code") == "hf-unread-tensors" for f in findings):
        return False
    if not all(isinstance(line, str) and (line.startswith("weight files named by ")
                                          or ": transformers could not build this model" in line)
               for line in incomplete):
        return False
    return _is_exl_folder(path, rec.get("stamp"))


def integrity_state(entry: Optional[dict], path: Optional[Path] = None) -> tuple[str, Optional[dict]]:
    """``(state, record)`` of the integrity record on registry *entry*:
    ``missing`` (none), ``unreadable`` (not the shape this localm writes),
    ``stale`` (another scanner version, except a result with nothing found from
    ``CLEAN_HOLDS_FROM`` on; or with *path* given the files changed since), ``pending`` (a scan started and did not finish), or ``fresh``.
    *record* is the stored dict for every state but ``missing`` and
    ``unreadable``, for ``fresh`` with its lines as ``_for_people`` gives them. A record with findings or an unfinished check of unchanged files stays
    ``fresh`` after the scanner, the loader or the own-code setting changed, and then carries
    ``outdated`` (True): only a result with nothing found goes ``stale`` for those, and for
    a changed scanner only one from before ``CLEAN_HOLDS_FROM``. A
    record that ``_judged_by_plain_names`` is ``stale``. Never raises."""
    rec = entry.get(INTEGRITY_KEY) if isinstance(entry, dict) else None
    if rec is None:
        return STATE_MISSING, None
    if not isinstance(rec, dict):
        return STATE_UNREADABLE, None
    if path is not None and _judged_by_plain_names(rec, path):
        return STATE_STALE, rec
    if rec.get("scanner") != SCANNER_VERSION:
        if _keeps_a_problem(rec, path):
            return STATE_FRESH, {**_for_people(rec), "outdated": True}
        if not (rec.get("scanner") in range(CLEAN_HOLDS_FROM, SCANNER_VERSION) and _record_valid(rec)
                and rec["verdict"] in (VERDICT_CLEAN, VERDICT_PARTIAL)):
            return STATE_STALE, rec
    if not _record_valid(rec):
        return STATE_UNREADABLE, None
    if path is not None and not stamp_current(path, rec.get("stamp")):
        return STATE_STALE, rec
    if (rec.get("loader") != _loader_now(rec.get("loader"))
            or (path is not None and path.is_dir() and isinstance(rec.get("hf_trust"), bool)
                and rec["hf_trust"] != _trust_setting())):
        if _keeps_a_problem(rec, path):
            return STATE_FRESH, {**_for_people(rec), "outdated": True}
        return STATE_STALE, rec
    if rec.get("verdict") == VERDICT_PENDING:
        return STATE_PENDING, rec
    return STATE_FRESH, _for_people(rec)


def integrity_summary(entry: Optional[dict], path: Path) -> Optional[dict]:
    """What the model list shows for the registry *entry* of the model at
    *path*: ``{"state": ...}`` from ``integrity_state``, plus for a fresh record
    its ``verdict``, ``severity``, finding messages, ``incomplete`` notes,
    ``not_judged`` notes (checks that were not made for this model), both
    ``without_quoted_commands``, ``scanned_at`` and ``acknowledged`` (when the user kept it, else None). None for a model the scan does not cover that has no
    record."""
    state, rec = integrity_state(entry, path)
    # A folder is not listed here: it is shown as not scanned until a scan reads it.
    if state in (STATE_MISSING, STATE_STALE) and not path.is_dir() and not scannable(path):
        return None
    out: dict = {"state": state}
    if state == STATE_FRESH and rec is not None:
        ack = acknowledgement(entry, path, rec)
        out.update({
            "verdict": rec["verdict"],
            "severity": rec.get("severity"),
            "findings": [f["message"] for f in rec["findings"]],
            "finding_codes": [f["code"] for f in rec["findings"]],
            "finding_count": rec.get("finding_count", len(rec["findings"])),
            "incomplete": [without_quoted_commands(line, path.name) for line in rec["incomplete"]],
            "not_judged": [without_quoted_commands(str(line), path.name) for line in rec.get("not_judged") or []],
            "scanned_at": rec.get("scanned_at"),
            "acknowledged": ack.get("at") if ack else None,
        })
    return out


def scrub_summary(summary: Optional[dict], show: Callable[[object], str]) -> Optional[dict]:
    """A copy of an ``integrity_summary`` result with every finding, incomplete
    and not-judged note passed through *show* (the caller's path formatter), so a
    note stored with a host path in it reaches a caller without that path. None
    for None."""
    if not isinstance(summary, dict):
        return summary
    out = dict(summary)
    for key in ("findings", "incomplete", "not_judged"):
        if isinstance(out.get(key), list):
            out[key] = [show(note) for note in out[key]]
    return out


# A command for a terminal in the text of an error, with the words that introduce it: in quotes
# up to the closing one, else with its options and, of an installation, the first package.
_PIP = r"(?:uv\s{1,3}|python3?\s{1,3}-m\s{1,3})?pip3?\s{1,3}install\b"
_OWN = r"localm\s{1,3}(?:setup-llama|scan|doctor|update)\b"
_WORD = r"""[^\s`'"();,]*[^\s`'"();,.]"""
_OPTIONS = rf"(?:\s{{1,3}}-{{1,2}}{_WORD}){{0,4}}"
_COMMAND = re.compile(
    r"[\s:;,-]{0,4}(?:\b(?:run|with|using|use|via)\b:?\s{1,3})?"
    rf"""(?:(?P<quote>[`'"])(?:{_PIP}|{_OWN})[^\n]{{0,200}}?(?P=quote)(?=[\s.,;:)]|$)"""
    rf"""|\b(?:{_PIP}{_OPTIONS}(?:\s{{1,3}}['"]?{_WORD}['"]?)?|{_OWN}{_OPTIONS}))""", re.I)


def without_commands(error: str) -> str:
    """The text of an *error* of a library or of the llama.cpp runtime, without the terminal
    commands in it, for the page."""
    return _COMMAND.sub("", error)


def without_quoted_commands(note: str, *names: str) -> str:
    """The *note* of a scan on a check it did not make, for the page: ``without_commands`` in
    the error it quotes in parentheses. What stands before that stays as it is, and so does a
    name of the model (*names*) at the start, whatever is in it."""
    start = max((len(n) for n in names if note.startswith(n)), default=0)
    before, bracket, quoted = note[start:].partition("(")
    return note[:start] + before + bracket + without_commands(quoted)


def state_words(summary: Optional[dict]) -> Optional[tuple[str, str]]:
    """``(label, tone)`` naming the scan state in *summary* (an
    ``integrity_summary`` result) for a text display. *tone* is ``bad``,
    ``warn``, ``ok`` or ``dim``. A fresh record whose verdict is not one this
    localm writes reads as an unreadable record, never as clean. None when
    *summary* is None."""
    if summary is None:
        return None
    state = summary.get("state")
    if state in (STATE_MISSING, STATE_STALE):
        return "not scanned", "dim"
    if state == STATE_PENDING:
        return "scan not finished", "dim"
    verdict = summary.get("verdict")
    if state != STATE_FRESH or not isinstance(verdict, str) or verdict not in _VERDICTS:
        return "scan record unreadable", "warn"
    if verdict == VERDICT_INCOMPLETE:
        return "scan incomplete", "warn"
    if verdict == VERDICT_CLEAN:
        return "checked, nothing found", "ok"
    if verdict == VERDICT_PARTIAL:
        return "partly checked", "dim"
    if verdict == VERDICT_FINDINGS:
        if summary.get("acknowledged"):
            return "kept as is", "warn"
        return ("check file", "warn") if summary.get("severity") == SEVERITY_MEDIUM else ("unsafe file", "bad")
    return "scan record unreadable", "warn"


def stored_result(entry: Optional[dict], path: Optional[Path] = None) -> Optional[dict]:
    """The integrity result stored on registry *entry* when ``integrity_state``
    calls it fresh; else None."""
    state, rec = integrity_state(entry, path)
    return rec if state == STATE_FRESH else None


def _record_codes(record: dict) -> set:
    codes = record.get("codes")
    if isinstance(codes, list):
        return {c for c in codes if isinstance(c, str)}
    return {f.get("code") for f in record.get("findings") or [] if isinstance(f, dict)}


def acknowledgement(entry: Optional[dict], path: Path, record: Optional[dict]) -> Optional[dict]:
    """The acknowledgement stored on registry *entry* when it still covers the
    findings of *record*: the model's files have the stamps they had when it
    was given, and every finding code in *record* was acknowledged. None
    otherwise, also when *record* has no findings."""
    ack = entry.get(ACK_KEY) if isinstance(entry, dict) else None
    if not isinstance(ack, dict) or not isinstance(record, dict):
        return None
    if record.get("verdict") != VERDICT_FINDINGS:
        return None
    if not _str_list(ack.get("codes")) or not isinstance(ack.get("stamp"), list):
        return None
    stamp = record.get("stamp")
    if ack.get("stamp") != stamp or not stamp_current(path, stamp):
        return None
    codes = _record_codes(record)
    if not codes or not codes <= set(ack["codes"]):
        return None
    return ack


def acknowledge(names: Iterable[str], path: Path, record: dict) -> dict:
    """Record on the registry entries *names* that the user keeps the model at
    *path* as it is despite the findings of *record*. The acknowledgement holds
    the files' current stamps and the finding codes, so a changed file or a new
    kind of finding is flagged again. Returns it. Raises OSError when the files
    cannot be stat'ed and ValueError when *record* has no findings."""
    from localm.config import update_registry
    if record.get("verdict") != VERDICT_FINDINGS:
        raise ValueError("there is no finding to acknowledge")
    stamp = record.get("stamp")
    if not stamp_current(path, stamp):
        raise OSError("the model's files cannot be read, or changed since their scan")
    ack = {"stamp": stamp, "codes": sorted(_record_codes(record)),
           "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    wanted = set(names)

    def _apply(reg: dict) -> None:
        for name in wanted:
            entry = reg.get(name)
            if isinstance(entry, dict):
                entry[ACK_KEY] = ack
    update_registry(_apply)
    return ack


def _store(names: Iterable[str], seen: dict, record: dict) -> None:
    """Store the result *record* on the entries *names*. An entry that has another file than
    in *seen*, the registry the scan started from, is left as it is."""
    from . import _entry_path
    from localm.config import update_registry
    from .found_scan import FOUND_KEY
    wanted = set(names)

    def _apply(reg: dict) -> None:
        for name in wanted:
            entry = reg.get(name)
            if isinstance(entry, dict) and _entry_path(entry) and _entry_path(entry) == _entry_path(seen.get(name)):
                entry[INTEGRITY_KEY] = record
                at = _entry_path(entry)
                if at and record.get("verdict") != VERDICT_PENDING and stamp_current(Path(at), record.get("stamp")):
                    entry.pop(FOUND_KEY, None)
    update_registry(_apply)


def _store_or_warn(names: list, seen: dict, record: dict) -> None:
    """:func:`_store`; a failure is logged at WARNING."""
    try:
        _store(names, seen, record)
    except Exception:  # noqa: BLE001 - the result is still shown; the store failure is logged.
        logger.warning("could not store the integrity result for %s", names[0], exc_info=True)


def _store_instead(names: list, path: Path, old: dict, record: dict) -> dict:
    """Store *record* on the entries *names* of the model at *path* that still hold *old*, the
    record it was made from. Returns the worst of *record* and the current results the other
    entries hold: one with findings, else one with an unfinished check, else *record*. A failure to store is logged at WARNING."""
    from localm.config import update_registry
    others: list = []

    def _apply(reg: dict) -> None:
        for name in names:
            entry = reg.get(name)
            if isinstance(entry, dict) and entry.get(INTEGRITY_KEY) == old:
                entry[INTEGRITY_KEY] = record
            else:
                others.append(entry)
    try:
        update_registry(_apply)
    except Exception:  # noqa: BLE001 - the result is still shown; the store failure is logged.
        logger.warning("could not store the integrity result for %s", names[0], exc_info=True)
    current = [record, *(r for r in (stored_result(entry, path) for entry in others)
                         if r is not None and not r.get("outdated"))]
    return next((r for v in (VERDICT_FINDINGS, VERDICT_INCOMPLETE) for r in current if r["verdict"] == v), record)


def not_found() -> list[str]:
    """The registered models with no usable path, or whose file or folder is not there."""
    from . import _entry_path
    from localm.config import load_registry
    out = []
    for name, entry in sorted(load_registry().items()):
        ep = _entry_path(entry)
        if ep is None or not Path(ep).exists():
            out.append(name)
    return out


def not_covered() -> list[str]:
    """The registered models whose files exist and hold nothing the scan
    checks."""
    from . import _entry_path
    from localm.config import load_registry
    out = []
    for name, entry in sorted(load_registry().items()):
        ep = _entry_path(entry)
        if ep is not None and Path(ep).exists() and not scannable(Path(ep)):
            out.append(name)
    return out


def _ask_loader_again(rec: dict, path: Path) -> bool:
    """Whether the loader of the model at *path* has to be asked again although its record *rec* is
    fresh and has nothing found: llama.cpp or transformers could not be used the last time, or a
    localm stored it that did not record which check a note is about, or that a single weight file
    and a GGUF inside a model folder did not get every check."""
    if "skipped" in rec:
        return rec["verdict"] == VERDICT_PARTIAL and (
            SKIP_BAD_LLAMA in rec["skipped"] or SKIP_NO_TRANSFORMERS in rec["skipped"])
    if rec["verdict"] == VERDICT_CLEAN:
        if path.is_dir():
            return any(_weight_kind(p) == "gguf" for p in _folder_weights(path))
        return _weight_kind(path) != "gguf"
    return rec["verdict"] == VERDICT_PARTIAL


def _with_loader_asked(rec: dict, path: Path) -> dict:
    """*rec* (``_ask_loader_again``) with the question about weights nothing uses asked again and
    what the scan of the file's bytes said kept, with its time and its stamp. Reads headers only."""
    report = ScanReport(path=str(path))
    for line in rec.get("not_judged") or []:
        if line.endswith(NO_RULE):
            report.skip(SKIP_FORMAT + line.split(" (")[0], line)
    try:
        _check_unused(path, _folder_weights(path) if path.is_dir() else _gguf_parts(path), report)
    except OSError as exc:
        report.incomplete.append(f"the model could not be read ({exception_reason(exc)})")
    return {**result_record(report, rec["stamp"]), "scanned_at": rec.get("scanned_at")}


def _files(registry: dict, want: Optional[set] = None) -> list[tuple[Path, list]]:
    """The files and folders of the registered models *want* (all when None) that the scan
    covers, each once with its names."""
    from . import _entry_path
    by_path: dict = {}
    for name, entry in sorted(registry.items()):
        if want is not None and name not in want:
            continue
        ep = _entry_path(entry)
        if ep is None:
            continue
        p = Path(ep)
        if not scannable(p):
            continue
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        by_path.setdefault(key, (p, []))[1].append(name)
    return list(by_path.values())


def names_to_scan_again(name: str) -> list:
    """Every name of the file of the registered model *name*. Raises LookupError when it is
    not registered, and ValueError when its file is not there or of a kind the scan does not
    check; the text says which."""
    from . import _entry_path
    from localm.config import load_registry
    registry = load_registry()
    if name not in registry:
        raise LookupError(f"{name} is not in the model list")
    path = _entry_path(registry[name])
    if not path or not Path(path).exists():
        raise ValueError(f"the file of {name} is not there")
    for _path, names in _files(registry):
        if name in names:
            return names
    raise ValueError(f"localm has no scan for the kind of model {name} is")


def _stored(registry: dict, names: list, path: Path) -> Optional[dict]:
    """The stored result of the file *path* with the registered *names*: a current one with
    findings, else a current clean one, else an ``outdated`` one with findings, else any."""
    first = {(False, VERDICT_FINDINGS): 0, (False, VERDICT_CLEAN): 1, (True, VERDICT_FINDINGS): 2}
    results = [r for n in names if (r := stored_result(registry.get(n), path)) is not None]
    return min(results, default=None, key=lambda r: first.get(
        (bool(r.get("outdated")), r["verdict"]), 3 + bool(r.get("outdated"))))


def _with_acknowledgement(registry: dict, names: list, path: Path, rec: dict) -> dict:
    """*rec* with ``"acknowledged"`` (when) if the user acknowledged its findings under one of
    *names*."""
    for n in names:
        if (ack := acknowledgement(registry.get(n), path, rec)) is not None:
            return {**rec, "acknowledged": ack.get("at")}
    return rec


def _keep_findings(report: ScanReport, old: dict) -> dict:
    """Puts back into *report* the findings of the stored result *old* that it lacks and whose
    check was not made this time: all of them when the scan is incomplete, those about weights
    nothing uses when their loader could not be asked, and none about a chat template that was
    checked in full this time. Returns what the record on *report* has
    to say about the findings that *old* counts but does not list."""
    asked = not _LOADER_NOT_ASKED.intersection(report.skipped) and not (
        report.findings and SKIP_UNUSED in report.skipped)
    if asked and not report.incomplete:
        return {}
    codes = _record_codes(old) if report.incomplete else _record_codes(old) & _LOADER_FINDINGS
    own = [(f.code, readable(f.message)) for f in report.findings]
    judged = tuple(f"{readable(where)}: the chat template " for where in report.linted)
    report.findings[:0] = [Finding(f["code"], f.get("severity") or SEVERITY_HIGH, f["message"]) for f in old["findings"]
                           if f["code"] in codes and (f["code"], f["message"]) not in own
                           and not (f["code"].startswith("template-") and f["message"].startswith(judged))]
    more = old["finding_count"] - len(old["findings"])
    if not more or not report.incomplete:
        return {}
    return {"finding_count": len(report.findings) + more, "codes": sorted(codes | {f.code for f in report.findings})}


def scan_registered(names: Optional[Iterable[str]] = None, *,
                    use_stored: bool = True, only_stored: bool = False,
                    on_result: Optional[Callable[[str, Path, ScanReport | None, dict], None]] = None,
                    on_progress: Optional[Callable[[str, int, int, int, int], None]] = None,
                    ) -> list[tuple[list, Path, dict]]:
    """Scan the registered models *names* (all when None), each distinct path
    once, and store each result on every entry of that path.

    With *use_stored*, a path whose stored result is still fresh (same scanner,
    same file stamps) and not ``outdated`` is not read again, and an entry of that path
    without a fresh result gets it; where ``_ask_loader_again``
    says so, only its loader is asked again. With *only_stored* as well nothing is
    read, asked or stored: a path without a result has an empty record. *on_progress*
    is called while a path is read, as ``(first_name, index, count, bytes_done, bytes_total)`` with
    *index* counting from 1 over the *count* paths.
    *on_result* is called per path with ``(first_name, path, report_or_None,
    record)``; the report is None for a stored result. Returns ``[(names,
    path, record), ...]``. A record with findings that the user acknowledged
    (``acknowledgement``) carries ``"acknowledged"`` (when) in what is passed and
    returned, never in what is stored. Entries whose path is missing or not scannable are
    skipped. While a path is read, a stored result with findings stays in place, and its
    findings stay when the new scan of the unchanged files did not make their check
    (``_keep_findings``). A failure to store a result is logged at WARNING and the result is still returned."""
    from localm.config import load_registry
    reg = load_registry()
    out = []
    files = _files(reg, set(names) if names is not None else None)
    for index, (p, entry_names) in enumerate(files, 1):
        rec = None
        report = None
        if only_stored:
            out.append((entry_names, p, _with_acknowledgement(reg, entry_names, p, _stored(reg, entry_names, p) or {})))
            continue
        if use_stored:
            rec = _stored(reg, entry_names, p)
            if rec is not None and rec.get("outdated"):
                rec = None
            if rec is not None and (bare := [n for n in entry_names if stored_result(reg.get(n), p) is None]):
                _store_or_warn(bare, reg, rec)
        if rec is not None and _ask_loader_again(rec, p):
            old, rec = rec, _with_loader_asked(rec, p)
            rec = _store_instead(entry_names, p, old, rec) if stamp_current(p, rec["stamp"]) else None
        if rec is None:
            before = file_stamp(p)
            old = _stored(reg, entry_names, p)
            if old is not None and old["verdict"] != VERDICT_FINDINGS:
                old = None
            try:
                if old is None:
                    _store(entry_names, reg, pending_record(before))
            except Exception:  # noqa: BLE001 - the scan still runs; the store failure is logged.
                logger.warning("could not mark the integrity scan of %s as started",
                               entry_names[0], exc_info=True)
            def _step(done: int, total: int, name=entry_names[0], at=index) -> None:
                if on_progress is not None:
                    on_progress(name, at, len(files), done, total)

            report = scan_model_path(p, progress=_step)
            if not stamp_current(p, before):
                old = None
                report.incomplete.append("the file changed while it was scanned; scan it again")
            kept = _keep_findings(report, old) if old is not None else {}
            rec = {**result_record(report, before), **kept}
            _store_or_warn(entry_names, reg, rec)
        rec = _with_acknowledgement(reg, entry_names, p, rec)
        if on_result is not None:
            on_result(entry_names[0], p, report, rec)
        out.append((entry_names, p, rec))
    return out


# GGUF findings a cleaned copy cannot fix.
_NOT_SANITIZABLE = frozenset({"gguf-dead-bytes", "gguf-truncated", "gguf-bad-alignment",
                              "gguf-unaligned-tensor", "gguf-overlapping-tensors"})


def _can_sanitize(path: Path, codes: set) -> bool:
    """Whether ``localm scan --sanitize`` can write a cleaned copy of the model
    at *path*, whose findings are *codes*: some finding is one a cleaned copy
    fixes."""
    return (any(c.startswith("template-") or (c.startswith("gguf-") and c not in _NOT_SANITIZABLE)
                for c in codes)
            and not path.is_dir() and _weight_kind(path) == "gguf")


def load_check(name: str, *, keep_anyway: bool = False) -> tuple[Optional[str], Optional[str]]:
    """``(refusal, note)`` for loading the registered model *name* without a
    person to ask (an MCP client). Uses the stored result when it is still
    fresh and reads the whole model now otherwise (``scan_registered``), so it may
    read the file and write the result to the registry. *refusal* names the
    unacknowledged findings, or says the scan failed; *note* says when the model
    was kept despite acknowledged findings or its scan could not check
    everything. A scan that could not check
    everything is a refusal unless *keep_anyway*. With *keep_anyway*,
    unacknowledged findings are acknowledged (``acknowledge``) and reported in
    *note* instead of refusing. Both None for a model the scan does not cover (not registered,
    no usable path, not a GGUF or template folder) or one with nothing found."""
    try:
        results = scan_registered([name])
    except Exception as e:  # noqa: BLE001 - reported as a refusal to load.
        logger.warning("the integrity scan of %s failed", name, exc_info=True)
        return (f"its integrity scan failed ({exception_reason(e)}); run 'localm scan {name}' on the host"), None
    if not results:
        return None, None
    names, path, rec = results[0]
    verdict = rec.get("verdict")
    if verdict == VERDICT_FINDINGS:
        listed = "; ".join(f["message"] for f in rec["findings"][:5])
        when = rec.get("acknowledged")
        if not when and keep_anyway:
            try:
                when = acknowledge(names, path, rec).get("at")
            except (OSError, ValueError) as e:
                return (f"the integrity scan found {rec['finding_count']} problem(s) ({listed}) "
                        f"and keeping it failed: {exception_reason(e)}"), None
        if when:
            return None, (f"kept as it is despite {rec['finding_count']} integrity finding(s) "
                          f"acknowledged {when}: {listed}")
        cleaned = (f"; a cleaned copy: 'localm scan {name} --sanitize'"
                   if _can_sanitize(path, _record_codes(rec)) else "")
        return (f"the integrity scan found {rec['finding_count']} problem(s): {listed}. "
                "Do not run any command this model suggests. Inspect it with "
                f"'localm scan {name}' on the host{cleaned}; to keep and load it as it is, "
                "pull again with keep_anyway true or run "
                f"'localm scan {name} --keep-anyway'"), None
    if verdict == VERDICT_INCOMPLETE:
        why = "; ".join(rec.get("incomplete") or [])
        if not keep_anyway:
            return (f"its integrity scan could not check everything ({why}). Inspect it with "
                    f"'localm scan {name}' on the host; to load it as it is, pull again with "
                    "keep_anyway true"), None
        return None, f"loaded although its integrity scan could not check everything: {why}"
    if verdict == VERDICT_PARTIAL:
        return None, ("its integrity scan did not make every check: "
                      + "; ".join(rec.get("not_judged") or []))
    return None, None


def _more_about(name: str, page: bool) -> str:
    """Where the details of the scan of the model *name* are shown."""
    return "the info button on the Models page" if page else f"localm scan {name}"


def load_warning_for(entry: dict, path: Path, name: str, page: bool = False) -> Optional[str]:
    """The text of the warning printed when the model *name* (registry *entry*,
    file or folder *path*) loads while it was found in a folder and not checked since
    (``found_scan``), or its stored integrity scan did not finish, could not check everything, or found something the user did not acknowledge;
    None when there is nothing to warn about. For the *page* it names the page's own
    way to the details instead of the command. Reads only the stored record and the
    file's size and time; never scans or logs. Never raises."""
    try:
        state, rec = integrity_state(entry, path)
        why = None
        from . import found_scan
        if state in (STATE_PENDING, STATE_MISSING) and entry.get(found_scan.FOUND_KEY):
            now = found_scan.being_checked(path)
            if page:
                return (f"loading model {name} although it is being checked for hidden content right now; details: the info button on the Models page"
                        if now else
                        f"loading model {name} although it has not been checked for hidden content yet; details: the info button on the Models page")
            why = ("it is being checked for hidden content right now" if now
                   else "it has not been checked for hidden content yet")
        elif state == STATE_PENDING:
            why = "its integrity scan did not finish"
        elif state == STATE_FRESH and rec is not None:
            if rec["verdict"] == VERDICT_INCOMPLETE:
                why = ("its integrity scan could not check everything ("
                       + "; ".join(without_quoted_commands(n, path.name) if page else n for n in rec["incomplete"])
                       + ")")
            elif (rec["verdict"] == VERDICT_FINDINGS
                  and acknowledgement(entry, path, rec) is None):
                why = (f"its integrity scan found {rec['finding_count']} problem(s): "
                       + "; ".join(f["message"] for f in rec["findings"][:3]))
        if why is None:
            return None
        return f"loading model {name} although {why}; details: {_more_about(name, page)}"
    except Exception as e:  # noqa: BLE001 - reported as the warning text.
        return f"could not read the integrity record of {name} ({exception_reason(e)})"


_PROBLEM_KEYS = {
    "unsafe file": "unsafe-file",
    "check file": "check-file",
    "scan incomplete": "incomplete",
    "scan record unreadable": "unreadable",
    "kept as is": "kept",
    "scan not finished": "not-finished",
}


def list_mark_shown(key: str, config: dict) -> bool:
    """Whether a model list draws the scan state *key* (a ``problem_state`` key) under *config*:
    every state with ``models_show_scan_marks`` on; with it off only ``unsafe-file``, and that
    only while ``models_show_unsafe_flag`` is on. A list's rule only: warnings and refusals at a
    load or pull do not depend on it."""
    if config.get("models_show_scan_marks") is True:
        return True
    return key == "unsafe-file" and config.get("models_show_unsafe_flag", True) is not False


def problem_state(summary: Optional[dict]) -> Optional[tuple[str, str]]:
    """``(key, label)`` of the scan state in *summary* (an ``integrity_summary``
    result) when it is a problem a model pick-list must show: key
    ``unsafe-file``, ``check-file``, ``incomplete``, ``unreadable``, ``kept`` or
    ``not-finished``, with its ``state_words`` label. None for a model that was
    checked clean or was not scanned, and for None."""
    words = state_words(summary)
    if words is None:
        return None
    key = _PROBLEM_KEYS.get(words[0])
    return (key, words[0]) if key is not None else None


def pick_warning(entry: dict, path: Path, name: str, page: bool = False) -> Optional[str]:
    """The warning to show where the user picks the model *name*: the text
    ``load_warning_for`` gives, else for a scan result that is unreadable or kept
    as is a line naming that state. *page* as there. None when there is nothing to
    warn about."""
    text = load_warning_for(entry, path, name, page)
    if text:
        return text
    problem = problem_state(integrity_summary(entry, path))
    if problem is not None and problem[0] in ("unreadable", "kept"):
        return f"{name}: {problem[1]}; details: {_more_about(name, page)}"
    return None


def unchecked_load_warning(path, name: Optional[str] = None, log: bool = True) -> Optional[str]:
    """Log a WARNING, and return its text, when the model file or folder *path*
    is about to load while the stored integrity scan of its registry entry did
    not finish, could not check everything, or found something the user did
    not acknowledge. The entry is *name* when that registered name has *path*
    as its file, else every registered name whose file *path* is. Returns None
    when there is nothing to warn about, including a model that is not
    registered, was never scanned or *path* is not a path. Reads only the stored record and the
    file's size and time; never scans. *log* False returns the text without
    logging it. Never raises: a failure to read the record is itself logged as a
    WARNING (when *log*) and returned."""
    if not isinstance(path, (str, os.PathLike)):
        return None
    try:
        from . import _entry_path
        from localm.config import load_registry
        reg = load_registry()
        target = Path(path)
        try:
            key = target.resolve()
        except OSError:
            key = target
        candidates = [name] if name is not None and name in reg else sorted(reg)
        for n in candidates:
            entry = reg.get(n)
            ep = _entry_path(entry)
            if ep is None or not isinstance(entry, dict):
                continue
            try:
                if Path(ep).resolve() != key:
                    continue
            except OSError:
                if Path(ep) != target:
                    continue
            msg = load_warning_for(entry, target, n)
            if msg is not None:
                if log:
                    logger.warning(msg)
                return msg
        return None
    except Exception as e:  # noqa: BLE001 - reported as a warning; the load goes on.
        if log:
            logger.warning("could not read the integrity record of %s", name or path,
                           exc_info=True)
        return f"could not read the integrity record of {name or path} ({exception_reason(e)})"


# A scan that reads less than this many bytes shows no progress of its own.
_PROGRESS_MIN_BYTES = 1024 * 1024 * 1024
# Without a terminal, a scan says where it is at least this often.
_PROGRESS_EVERY_S = 30.0


@contextlib.contextmanager
def console_progress():
    """A ``scan_registered`` *on_progress* that shows how far each large model
    has been read: a live bar at a terminal, else one line per tenth."""
    from . import _shared
    from ._shared import console
    from rich.markup import escape
    from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

    if console.is_terminal and not _shared._gui_job():
        with Progress(TextColumn("[dim]{task.description}[/dim]"), BarColumn(),
                      TaskProgressColumn(), transient=True, console=console) as bar:
            tasks: dict = {}

            def _show(name, index, count, done, total) -> None:
                if total < _PROGRESS_MIN_BYTES:
                    return
                if name not in tasks:
                    tasks[name] = bar.add_task(
                        f"Scanning {escape(name)} ({index}/{count})", total=total)
                bar.update(tasks[name], completed=done)
                if done >= total:
                    bar.remove_task(tasks.pop(name))

            yield _show
        return

    said: dict = {}
    last = [time.monotonic()]

    def _line(name, index, count, done, total) -> None:
        tenth = done * 10 // total if total else 10
        due = time.monotonic() - last[0] >= _PROGRESS_EVERY_S
        big = total >= _PROGRESS_MIN_BYTES and tenth > said.get(name, 0)
        if due or big:
            said[name] = tenth
            last[0] = time.monotonic()
            percent = done * 100 // total if total else 100
            console.print(f"Scanning {name} ({index}/{count}): {percent}%",
                          markup=False, highlight=False)

    yield _line


def _path_stamp(path: Path) -> Optional[tuple]:
    """Size and time of the file or folder *path* itself, or None."""
    try:
        st = path.stat()
    except (OSError, ValueError):
        return None
    return st.st_size, st.st_mtime_ns


def registry_snapshot() -> dict:
    """``{name: (path, stamp)}`` of every registry entry, to find later which
    entries a pull or an add created or changed."""
    from . import _entry_path
    from localm.config import load_registry
    snap = {}
    for name, entry in load_registry().items():
        ep = _entry_path(entry)
        if ep is not None:
            snap[name] = (ep, _path_stamp(Path(ep)))
    return snap


def changed_since(snapshot: dict) -> list[str]:
    """Names of registry entries that are new since *snapshot* or whose path or
    files changed."""
    from . import _entry_path
    from localm.config import load_registry
    out = []
    for name, entry in load_registry().items():
        ep = _entry_path(entry)
        if ep is None:
            continue
        before = snapshot.get(name)
        if before is None or before[0] != ep or before[1] != _path_stamp(Path(ep)):
            out.append(name)
    return out


def scan_after_change(snapshot: dict, keep_anyway: bool = False) -> None:
    """Scan and report every registry entry created or changed since
    *snapshot*. For a model with findings the user has not acknowledged,
    *keep_anyway* acknowledges them; otherwise, at a terminal, the user is asked
    whether to keep the model as it is. Never raises: a scan that cannot run is
    reported as not done."""
    from . import _shared
    from ._shared import console
    from rich.markup import escape
    try:
        names = changed_since(snapshot)
        if not names:
            return
        with console_progress() as progress:
            rows = scan_registered(names, on_progress=progress,
                                   on_result=lambda n, p, r, rec: print_report(n, rec, report=r))
        flagged = 0
        for entry_names, path, rec in rows:
            if rec.get("verdict") == VERDICT_FINDINGS and not rec.get("acknowledged"):
                if not offer_keep_anyway(entry_names, path, rec, keep_anyway):
                    flagged += 1
        if _shared._gui_job():
            _close_gui_job(flagged)
    except Exception as exc:  # noqa: BLE001 - the pull or add already succeeded; say the scan did not run.
        logger.warning("integrity scan after a registry change failed", exc_info=True)
        console.print(f"[yellow]The integrity scan did not run:[/yellow] {escape(str(exc))}. {how_to_scan()}")
        if _shared._gui_job():
            _close_gui_job(0)


def how_to_scan() -> str:
    """The sentence (console markup) after a scan of a new model that did not run: in a GUI job
    the page's own way, else the command."""
    from . import _shared
    if _shared._gui_job():
        return "To check the new model, click Run model scan in Settings > System."
    return "Run [bold]localm scan[/bold] to check the new model."


def _close_gui_job(flagged: int) -> None:
    """End a GUI job's output with its result line, after the scan reports: the
    folder import's summary (with the count of models that have scan findings
    appended) when the job was a folder import, else a line naming the count when
    there is one. Without a summary and without findings nothing is added."""
    from . import _shared
    from ._shared import console
    note = (f"{flagged} with scan findings (see the Models page)" if flagged else "")
    summary = _shared._take_import_summary()
    if summary:
        _shared._import_status(f"{summary}, {note}" if note else summary, one_line=True)
    elif flagged:
        console.print(f"{flagged} model(s) with scan findings (see the Models page)",
                      markup=False, highlight=False, soft_wrap=True)


def ask_to_keep(name: str) -> bool:
    """Ask at the terminal whether to keep the model *name* despite its findings; False
    without a terminal."""
    import click
    import localm.model_manager as _mm
    return _mm.can_prompt() and click.confirm(
        f"Keep {name} as it is anyway? (asked again only when the file changes)", default=False)


def offer_keep_anyway(names: list, path: Path, record: dict, keep_anyway: bool) -> bool:
    """Ask whether to keep the model *names* at *path* as it is despite the
    findings of *record*, and acknowledge them on a yes; *keep_anyway* is a yes
    given in advance. Without a terminal and without *keep_anyway* nothing is
    asked (the report already names ``--keep-anyway``). Returns True when the
    findings were acknowledged."""
    import localm.model_manager as _mm
    from ._shared import console
    from rich.markup import escape
    label = escape(names[0])
    if not keep_anyway:
        if not _mm.can_prompt():
            return False
        if not ask_to_keep(names[0]):
            console.print(f"    [dim]{label} stays flagged.[/dim]")
            return False
    try:
        acknowledge(names, path, record)
    except (OSError, ValueError) as exc:
        console.print(f"[red]Could not record that {label} is kept as it is:[/red] "
                      f"{escape(str(exc))}")
        return False
    console.print(f"[yellow]![/yellow] {label} is kept as it is; its findings are acknowledged "
                  "and shown again only when the file changes.")
    return True


def print_report(name: str, record: dict, *, report: Optional[ScanReport] = None,
                 verbose: bool = False, is_gguf: Optional[bool] = None,
                 can_keep: bool = True, gui: Optional[bool] = None) -> None:
    """Show the integrity result *record* of the model *name* on the console.
    *report*, when given, adds the evidence of each finding; *verbose* lists
    every check that ran; *can_keep* False leaves out the keep-it option (the
    scanned path is not a registered model); *gui* True words the options for
    the Models page instead of the command line (default: True in a GUI job)."""
    from . import _shared
    from ._shared import console
    if gui is None:
        gui = _shared._gui_job()
    from rich.markup import escape
    verdict = record.get("verdict")
    label = escape(name)
    if verdict == VERDICT_FINDINGS and record.get("acknowledged"):
        console.print(f"[yellow]![/yellow] Integrity scan of [bold]{label}[/bold] found "
                      f"{record.get('finding_count', len(record.get('findings') or []))} "
                      f"problem(s), kept as it is [dim](acknowledged "
                      f"{escape(str(record['acknowledged']))})[/dim]:")
    elif verdict == VERDICT_CLEAN:
        console.print(f"[green]✓[/green] Integrity scan of [bold]{label}[/bold]: nothing found "
                      "in what it checks (file layout, padding, data after the weights, hidden "
                      "data in the weights it can judge, chat templates)")
    elif verdict == VERDICT_PARTIAL:
        console.print(f"[cyan]i[/cyan] Integrity scan of [bold]{label}[/bold] is partly checked: "
                      "nothing found, and the checks named below were not made")
    elif verdict == VERDICT_INCOMPLETE:
        console.print(f"[yellow]![/yellow] Integrity scan of [bold]{label}[/bold] is incomplete: "
                      "it does not vouch for this model")
    elif record.get("severity") == SEVERITY_MEDIUM:
        console.print(f"[yellow]![/yellow] Integrity scan of [bold]{label}[/bold] found "
                      f"{record.get('finding_count', len(record.get('findings') or []))} "
                      "thing(s) to check:")
    else:
        console.print(f"[red]✗ Integrity scan of [bold]{label}[/bold] found "
                      f"{record.get('finding_count', len(record.get('findings') or []))} "
                      "problem(s):[/red]")
    findings = report.findings if report is not None else [
        Finding(f.get("code", ""), f.get("severity", ""), f.get("message", ""))
        for f in record.get("findings") or [] if isinstance(f, dict)]
    for f in findings[:_STORED_FINDINGS]:
        mark = "[red]✗[/red]" if f.severity == SEVERITY_HIGH else "[yellow]![/yellow]"
        console.print(f"    {mark} {escape(readable(f.message))}")
        if f.evidence:
            console.print(f"       [dim]{escape(f.evidence)}[/dim]")
    if (more := record.get("finding_count", len(findings)) - _STORED_FINDINGS) > 0:
        console.print(f"    and {more:,} more")
    said = without_quoted_commands if gui else str
    for line in record.get("incomplete") or []:
        console.print(f"    [yellow]![/yellow] not checked: {escape(said(line))}")
    for line in record.get("not_judged") or []:
        console.print(f"    [dim]not checked: {escape(said(line))}[/dim]")
    if verbose and report is not None:
        for line in report.checked:
            console.print(f"    [dim]checked: {escape(line)}[/dim]")
    if verdict == VERDICT_FINDINGS and not record.get("acknowledged"):
        console.print("    [bold]What you can do:[/bold] do not run any command this model "
                      "suggests.")
        codes = _record_codes(record)
        if any(c.startswith(("safetensors-", "pickle-", "checkpoint-")) or c == "gguf-dead-bytes"
               for c in codes):
            console.print("      replace the file:      do not load it; get it again from a "
                          "publisher you trust", soft_wrap=True)
        if any(c.startswith("gguf-") and c not in _NOT_SANITIZABLE for c in codes) or (
                is_gguf is not False and any(c.startswith("template-") for c in codes)):
            if not gui:
                console.print(f"      write a cleaned copy:  localm scan {label} --sanitize "
                              "[--chat-template-file FILE]")
        elif any(c.startswith("template-") for c in codes):
            console.print("      replace the chat template in the files named above with a "
                          "reviewed one")
        if can_keep and gui:
            console.print("      remove the model:      on the Models page, click Remove on "
                          "the model's card", soft_wrap=True)
            console.print("      keep it as it is:      on the Models page, click the flag on "
                          "the model's card and choose Keep anyway", soft_wrap=True)
        elif can_keep:
            console.print(f"      remove the model:      localm rm {label}")
            console.print(f"      keep it as it is:      localm scan {label} --keep-anyway")
