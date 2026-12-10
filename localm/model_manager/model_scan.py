# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity scan of registered models: hidden data in a GGUF file and a
poisoned chat template in a GGUF or a Hugging Face model folder.

``scan_model_path`` scans one model; ``scan_registered`` scans registry entries
and stores each result on the entry (``integrity``) together with the file
stamps it was computed from; ``stored_result`` returns a stored result only
while those stamps still match. ``acknowledge`` records the user's choice to
keep a model with findings as it is (``integrity_ack``); ``acknowledgement``
returns it only while the files and the findings are the ones acknowledged.
``print_report`` shows a result on the console.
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
ACK_KEY = "integrity_ack"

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
        "codes": sorted({f.code for f in report.findings}),
        "incomplete": list(report.incomplete),
        "sampled": list(report.sampled),
    }


def stored_result(entry: Optional[dict], path: Optional[Path] = None) -> Optional[dict]:
    """The integrity result stored on registry *entry* when it came from this
    scanner version and, with *path* given, the model's files still have the
    stamps it was computed from; else None."""
    rec = entry.get(INTEGRITY_KEY) if isinstance(entry, dict) else None
    if not isinstance(rec, dict) or rec.get("scanner") != SCANNER_VERSION:
        return None
    if path is not None and (rec.get("stamp") is None or rec.get("stamp") != file_stamp(path)):
        return None
    return rec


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
    stamp = file_stamp(path)
    if stamp is None or ack.get("stamp") != stamp:
        return None
    codes = _record_codes(record)
    if not codes or not codes <= set(ack.get("codes") or []):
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
    stamp = file_stamp(path)
    if stamp is None:
        raise OSError(f"{path} cannot be read")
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
    path, record), ...]``. A record with findings that the user acknowledged
    (``acknowledgement``) carries ``"acknowledged"`` (when) in what is passed and
    returned, never in what is stored. Entries whose path is missing or not scannable are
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
            before = file_stamp(p)
            report = scan_model_path(p, deep=deep)
            if file_stamp(p) != before:
                report.incomplete.append("the file changed while it was scanned; scan it again")
            rec = result_record(report, before, deep)
            try:
                _store(entry_names, rec)
            except Exception:  # noqa: BLE001 - the result is still shown; the store failure is logged.
                logger.warning("could not store the integrity result for %s", entry_names[0],
                               exc_info=True)
        for n in entry_names:
            ack = acknowledgement(reg.get(n), p, rec)
            if ack is not None:
                rec = {**rec, "acknowledged": ack.get("at")}
                break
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


def scan_after_change(snapshot: dict, keep_anyway: bool = False) -> None:
    """Scan and report every registry entry created or changed since
    *snapshot*. For a model with findings the user has not acknowledged,
    *keep_anyway* acknowledges them; otherwise, at a terminal, the user is asked
    whether to keep the model as it is. Never raises: a scan that cannot run is
    reported as not done."""
    from ._shared import console
    from rich.markup import escape
    try:
        names = changed_since(snapshot)
        if not names:
            return
        rows = scan_registered(names, on_result=lambda n, p, r, rec: print_report(n, rec, report=r))
        for entry_names, path, rec in rows:
            if rec.get("verdict") == VERDICT_FINDINGS and not rec.get("acknowledged"):
                offer_keep_anyway(entry_names, path, rec, keep_anyway)
    except Exception as exc:  # noqa: BLE001 - the pull or add already succeeded; say the scan did not run.
        logger.warning("integrity scan after a registry change failed", exc_info=True)
        console.print(f"[yellow]The integrity scan did not run:[/yellow] {escape(str(exc))}. "
                      "Run [bold]localm scan[/bold] to check the new model.")


def offer_keep_anyway(names: list, path: Path, record: dict, keep_anyway: bool) -> bool:
    """Ask whether to keep the model *names* at *path* as it is despite the
    findings of *record*, and acknowledge them on a yes; *keep_anyway* is a yes
    given in advance. Without a terminal and without *keep_anyway* nothing is
    asked (the report already names ``--keep-anyway``). Returns True when the
    findings were acknowledged."""
    import click
    import localm.model_manager as _mm
    from ._shared import console
    from rich.markup import escape
    label = escape(names[0])
    if not keep_anyway:
        if not _mm.can_prompt():
            return False
        if not click.confirm(f"Keep {names[0]} as it is anyway? (asked again only when the "
                             "file changes)", default=False):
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
                 verbose: bool = False, is_gguf: Optional[bool] = None) -> None:
    """Show the integrity result *record* of the model *name* on the console.
    *report*, when given, adds the evidence of each finding; *verbose* lists
    every check that ran."""
    from ._shared import console
    from rich.markup import escape
    verdict = record.get("verdict")
    label = escape(name)
    if verdict == VERDICT_FINDINGS and record.get("acknowledged"):
        console.print(f"[yellow]![/yellow] Integrity scan of [bold]{label}[/bold] found "
                      f"{record.get('finding_count', len(record.get('findings') or []))} "
                      f"problem(s), kept as it is [dim](acknowledged "
                      f"{escape(str(record['acknowledged']))})[/dim]:")
    elif verdict == VERDICT_CLEAN:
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
    if verdict == VERDICT_FINDINGS and not record.get("acknowledged"):
        console.print("    [bold]What you can do:[/bold] do not run any command this model "
                      "suggests.")
        if is_gguf is not False:
            console.print(f"      write a cleaned copy:  localm scan {label} --sanitize "
                          "[--chat-template-file FILE]")
        else:
            console.print("      replace the chat template in the files named above with a "
                          "reviewed one")
        console.print(f"      remove the model:      localm rm {label}")
        console.print(f"      keep it as it is:      localm scan {label} --keep-anyway")
