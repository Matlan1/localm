# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity scan of registered models: hidden data in a GGUF file and a
poisoned chat template in a GGUF or a Hugging Face model folder.

``scan_model_path`` scans one model; ``scan_registered`` scans registry entries
and stores each result on the entry (``integrity``) together with the file
stamps it was computed from; ``stored_result`` returns a stored result only
while those stamps still match. ``print_report`` shows a result on the console.
"""
from __future__ import annotations

import json
from datetime import datetime, UTC
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..debuglog import logger
from .gguf import _starts_with_gguf_magic, scan_gguf, split_gguf_parts
from .template_lint import (SCANNER_VERSION, SEVERITY_HIGH, VERDICT_CLEAN, VERDICT_FINDINGS,
                            VERDICT_INCOMPLETE, VERDICT_SAMPLED, Finding, ScanReport,
                            lint_chat_template)

INTEGRITY_KEY = "integrity"

# Hugging Face folder files that can carry a chat template.
_HF_TEMPLATE_FILES = ("tokenizer_config.json", "chat_template.jinja", "chat_template.json",
                      "processor_config.json")
# Largest template file read from a Hugging Face folder.
_HF_TEMPLATE_MAX_BYTES = 8 * 1024 * 1024
_STORED_FINDINGS = 20


def _gguf_parts(path: Path) -> list[Path]:
    parts = split_gguf_parts(path.name)
    return [path.parent / p for p in parts] if parts else [path]


def scannable(path: Path) -> bool:
    """True when *path* is a model the scan covers: a GGUF file or a folder that
    holds a Hugging Face template file."""
    try:
        if path.is_dir():
            return any((path / n).is_file() for n in _HF_TEMPLATE_FILES)
        return path.is_file() and _starts_with_gguf_magic(path)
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
            report.incomplete.append(f"{name} could not be read ({exc})")
            continue
        if name.endswith(".jinja"):
            out.append((name, text))
            continue
        try:
            data = json.loads(text)
        except ValueError as exc:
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
    for p in sorted(folder.glob("additional_chat_templates/*.jinja")):
        try:
            out.append((f"additional_chat_templates/{p.name}", p.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError) as exc:
            report.incomplete.append(f"{p.name} could not be read ({exc})")
    return out


def scan_model_path(path: Path, deep: bool = False) -> ScanReport:
    """Scan the model at *path*: every part of a GGUF model (a split model's
    other parts are found beside it), or the chat templates of a Hugging Face
    folder. Never raises; a model the scan does not cover gives a report whose
    ``incomplete`` says so."""
    path = Path(path)
    report = ScanReport(path=str(path))
    try:
        if path.is_dir():
            templates = _hf_templates(path, report)
            for where, text in templates:
                report.findings.extend(lint_chat_template(text, where))
            report.checked.append(f"chat templates linted: {len(templates)}")
            return report
        parts = _gguf_parts(path)
        for part in parts:
            if not part.is_file():
                report.incomplete.append(f"split part {part.name} is missing")
                continue
            report.merge(scan_gguf(part, deep=deep))
    except OSError as exc:
        report.incomplete.append(f"the model could not be read ({exc})")
    return report


def file_stamp(path: Path) -> Optional[list]:
    """``[[name, size, mtime_ns], ...]`` of the files the scan of *path* reads,
    or None when one cannot be stat'ed."""
    path = Path(path)
    try:
        if path.is_dir():
            files = [path / n for n in _HF_TEMPLATE_FILES if (path / n).is_file()]
            files += sorted(path.glob("additional_chat_templates/*.jinja"))
        else:
            files = _gguf_parts(path)
        out = []
        for p in files:
            st = p.stat()
            out.append([p.name, st.st_size, st.st_mtime_ns])
        return out
    except OSError:
        return None


def result_record(report: ScanReport, stamp: Optional[list], deep: bool) -> dict:
    """The dict stored on a registry entry for *report*."""
    return {
        "scanner": SCANNER_VERSION,
        "verdict": report.verdict,
        "deep": bool(deep),
        "stamp": stamp,
        "scanned_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "findings": [{"code": f.code, "severity": f.severity, "message": f.message}
                     for f in report.findings[:_STORED_FINDINGS]],
        "finding_count": len(report.findings),
        "incomplete": list(report.incomplete),
        "sampled": list(report.sampled),
    }


def stored_result(entry: dict, path: Optional[Path] = None) -> Optional[dict]:
    """The integrity result stored on registry *entry* when it came from this
    scanner version and, with *path* given, the model's files still have the
    stamps it was computed from; else None."""
    rec = entry.get(INTEGRITY_KEY) if isinstance(entry, dict) else None
    if not isinstance(rec, dict) or rec.get("scanner") != SCANNER_VERSION:
        return None
    if path is not None and (rec.get("stamp") is None or rec.get("stamp") != file_stamp(path)):
        return None
    return rec


def _store(names: Iterable[str], record: dict) -> None:
    from . import _entry_path
    from localm.config import update_registry
    wanted = set(names)

    def _apply(reg: dict) -> None:
        for name in wanted:
            entry = reg.get(name)
            if isinstance(entry, dict) and _entry_path(entry):
                entry[INTEGRITY_KEY] = record
    update_registry(_apply)


def scan_registered(names: Optional[Iterable[str]] = None, *, deep: bool = False,
                    use_stored: bool = True,
                    on_result: Optional[Callable[[str, Path, ScanReport | None, dict], None]] = None,
                    ) -> list[tuple[list, Path, dict]]:
    """Scan the registered models *names* (all when None), each distinct path
    once, and store each result on every entry of that path.

    With *use_stored*, a path whose stored result is still fresh (same scanner,
    same file stamps, and deep when *deep* is asked) is not read again.
    *on_result* is called per path with ``(first_name, path, report_or_None,
    record)``; the report is None for a stored result. Returns ``[(names,
    path, record), ...]``. Entries whose path is missing or not scannable are
    skipped. A failure to store a result is logged at WARNING and the result is
    still returned."""
    from . import _entry_path
    from localm.config import load_registry
    reg = load_registry()
    want = set(names) if names is not None else None
    by_path: dict = {}
    for name, entry in sorted(reg.items()):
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
    out = []
    for _key, (p, entry_names) in by_path.items():
        rec = None
        report = None
        if use_stored:
            for n in entry_names:
                rec = stored_result(reg.get(n), p)
                if rec is not None and (rec.get("deep") or not deep):
                    break
                rec = None
        if rec is None:
            report = scan_model_path(p, deep=deep)
            rec = result_record(report, file_stamp(p), deep)
            try:
                _store(entry_names, rec)
            except Exception:  # noqa: BLE001 - the result is still shown; the store failure is logged.
                logger.warning("could not store the integrity result for %s", entry_names[0],
                               exc_info=True)
        if on_result is not None:
            on_result(entry_names[0], p, report, rec)
        out.append((entry_names, p, rec))
    return out


def registry_snapshot() -> dict:
    """``{name: (path, stamp)}`` of every registry entry, to find later which
    entries a pull or an add created or changed."""
    from . import _entry_path
    from localm.config import load_registry
    snap = {}
    for name, entry in load_registry().items():
        ep = _entry_path(entry)
        if ep is not None:
            snap[name] = (ep, file_stamp(Path(ep)))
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
        if before is None or before[0] != ep or before[1] != file_stamp(Path(ep)):
            out.append(name)
    return out


def scan_after_change(snapshot: dict) -> None:
    """Scan and report every registry entry created or changed since
    *snapshot*. Never raises: a scan that cannot run is reported as not done."""
    from ._shared import console
    from rich.markup import escape
    try:
        names = changed_since(snapshot)
        if names:
            scan_registered(names, on_result=lambda n, p, r, rec: print_report(n, rec, report=r))
    except Exception as exc:  # noqa: BLE001 - the pull or add already succeeded; say the scan did not run.
        logger.warning("integrity scan after a registry change failed", exc_info=True)
        console.print(f"[yellow]The integrity scan did not run:[/yellow] {escape(str(exc))}. "
                      "Run [bold]localm scan[/bold] to check the new model.")


def print_report(name: str, record: dict, *, report: Optional[ScanReport] = None,
                 verbose: bool = False, is_gguf: Optional[bool] = None) -> None:
    """Show the integrity result *record* of the model *name* on the console.
    *report*, when given, adds the evidence of each finding; *verbose* lists
    every check that ran."""
    from ._shared import console
    from rich.markup import escape
    verdict = record.get("verdict")
    label = escape(name)
    if verdict == VERDICT_CLEAN:
        console.print(f"[green]✓[/green] Integrity scan of [bold]{label}[/bold]: no hidden data, "
                      "no suspicious chat template")
    elif verdict == VERDICT_SAMPLED:
        console.print(f"[green]✓[/green] Integrity scan of [bold]{label}[/bold]: nothing found "
                      "[dim](part of the data was sampled, not read in full)[/dim]")
    elif verdict == VERDICT_INCOMPLETE:
        console.print(f"[yellow]![/yellow] Integrity scan of [bold]{label}[/bold] is incomplete: "
                      "it does not vouch for this model")
    else:
        console.print(f"[red]✗ Integrity scan of [bold]{label}[/bold] found "
                      f"{record.get('finding_count', len(record.get('findings') or []))} "
                      "problem(s):[/red]")
    findings = report.findings if report is not None else [
        Finding(f.get("code", ""), f.get("severity", ""), f.get("message", ""))
        for f in record.get("findings") or [] if isinstance(f, dict)]
    for f in findings:
        mark = "[red]✗[/red]" if f.severity == SEVERITY_HIGH else "[yellow]![/yellow]"
        console.print(f"    {mark} {escape(f.message)}")
        if f.evidence:
            console.print(f"       [dim]{escape(f.evidence)}[/dim]")
    for line in record.get("incomplete") or []:
        console.print(f"    [yellow]![/yellow] not checked: {escape(line)}")
    if verbose or verdict == VERDICT_SAMPLED:
        for line in record.get("sampled") or []:
            console.print(f"    [dim]sampled: {escape(line)}[/dim]")
    if verbose and report is not None:
        for line in report.checked:
            console.print(f"    [dim]checked: {escape(line)}[/dim]")
    if verdict == VERDICT_FINDINGS:
        console.print("    [bold]What you can do:[/bold] do not run any command this model "
                      "suggests.")
        if is_gguf is not False:
            console.print(f"      write a cleaned copy:  localm scan {label} --sanitize "
                          "[--chat-template-file FILE]")
        else:
            console.print("      replace the chat template in the files named above with a "
                          "reviewed one")
        console.print(f"      remove the model:      localm rm {label}")
