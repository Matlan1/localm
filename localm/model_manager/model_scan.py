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
import os
from datetime import datetime, UTC
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..debuglog import logger
from .gguf import _starts_with_gguf_magic, scan_gguf, split_gguf_parts
from .template_lint import (LINT_MAX_TEMPLATES, SCANNER_VERSION, SEVERITY_HIGH, SEVERITY_MEDIUM,
                            VERDICT_CLEAN, VERDICT_FINDINGS, VERDICT_INCOMPLETE, VERDICT_SAMPLED,
                            Finding, ScanReport, exception_reason, lint_all_into)

INTEGRITY_KEY = "integrity"
ACK_KEY = "integrity_ack"

# The verdict of a record written before a scan starts; it stays when the scan
# is interrupted.
VERDICT_PENDING = "pending"
_VERDICTS = frozenset({VERDICT_CLEAN, VERDICT_FINDINGS, VERDICT_INCOMPLETE, VERDICT_SAMPLED,
                       VERDICT_PENDING})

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


def scan_model_path(path: Path, deep: bool = False) -> ScanReport:
    """Scan the model at *path*: every part of a GGUF model (a split model's
    other parts are found beside it), or the chat templates of a Hugging Face
    folder. Never raises; a model the scan does not cover gives a report whose
    ``incomplete`` says so."""
    path = Path(path)
    report = ScanReport(path=str(path))
    try:
        if path.is_dir():
            linted = lint_all_into(report, _hf_templates(path, report))
            report.checked.append(f"chat templates linted: {linted}")
            return report
        parts = _gguf_parts(path)
        for part in parts:
            if not part.is_file():
                report.incomplete.append(f"split part {part.name} is missing")
                continue
            report.merge(scan_gguf(part, deep=deep))
    except OSError as exc:
        report.incomplete.append(f"the model could not be read ({exception_reason(exc)})")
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
        "severity": report.severity,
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


def pending_record(stamp: Optional[list]) -> dict:
    """The record stored on an entry while its scan runs."""
    return {"scanner": SCANNER_VERSION, "verdict": VERDICT_PENDING, "severity": None,
            "deep": False, "stamp": stamp,
            "scanned_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "findings": [], "finding_count": 0, "codes": [], "incomplete": [], "sampled": []}


def _str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _record_valid(rec) -> bool:
    """True when *rec* has the shape ``result_record`` writes and its parts
    agree with its verdict: ``clean`` and ``pending`` carry no findings, notes
    or severity and a count of 0; ``findings`` carries at least one stored
    finding, a severity, and a count that equals the stored findings or, when
    the stored list was cut at its maximum, exceeds them; ``incomplete`` carries
    a note and ``sampled`` a sampling note, both with no findings."""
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
    if not (_str_list(rec.get("incomplete")) and _str_list(rec.get("sampled"))
            and _str_list(rec.get("codes")) and isinstance(count, int) and not isinstance(count, bool)
            and severity in (None, SEVERITY_HIGH, SEVERITY_MEDIUM)
            and (stamp is None or isinstance(stamp, list))):
        return False
    incomplete, sampled = rec["incomplete"], rec["sampled"]
    if verdict == VERDICT_FINDINGS:
        cut = len(findings) == _STORED_FINDINGS and count > len(findings)
        return bool(findings) and severity is not None and (count == len(findings) or cut)
    if findings or count != 0 or severity is not None:
        return False
    if verdict == VERDICT_INCOMPLETE:
        return bool(incomplete)
    if verdict == VERDICT_SAMPLED:
        return bool(sampled) and not incomplete
    return not incomplete and not sampled


def integrity_state(entry: Optional[dict], path: Optional[Path] = None) -> tuple[str, Optional[dict]]:
    """``(state, record)`` of the integrity record on registry *entry*:
    ``missing`` (none), ``unreadable`` (not the shape this localm writes),
    ``stale`` (another scanner version, or with *path* given the files changed
    since), ``pending`` (a scan started and did not finish), or ``fresh``.
    *record* is the stored dict for every state but ``missing`` and
    ``unreadable``. Never raises."""
    rec = entry.get(INTEGRITY_KEY) if isinstance(entry, dict) else None
    if rec is None:
        return STATE_MISSING, None
    if not isinstance(rec, dict):
        return STATE_UNREADABLE, None
    if rec.get("scanner") != SCANNER_VERSION:
        return STATE_STALE, rec
    if not _record_valid(rec):
        return STATE_UNREADABLE, None
    if path is not None and (rec.get("stamp") is None or rec.get("stamp") != file_stamp(path)):
        return STATE_STALE, rec
    if rec.get("verdict") == VERDICT_PENDING:
        return STATE_PENDING, rec
    return STATE_FRESH, rec


def integrity_summary(entry: Optional[dict], path: Path) -> Optional[dict]:
    """What the model list shows for the registry *entry* of the model at
    *path*: ``{"state": ...}`` from ``integrity_state``, plus for a fresh record
    its ``verdict``, ``severity``, finding messages, ``incomplete`` and
    ``sampled`` notes, ``scanned_at`` and ``acknowledged`` (when the user kept
    it, else None). None for a model the scan does not cover that has no
    record."""
    state, rec = integrity_state(entry, path)
    if state in (STATE_MISSING, STATE_STALE) and not scannable(path):
        return None
    out: dict = {"state": state}
    if state == STATE_FRESH and rec is not None:
        ack = acknowledgement(entry, path, rec)
        out.update({
            "verdict": rec["verdict"],
            "severity": rec.get("severity"),
            "findings": [f["message"] for f in rec["findings"]],
            "incomplete": list(rec["incomplete"]),
            "sampled": list(rec["sampled"]),
            "scanned_at": rec.get("scanned_at"),
            "acknowledged": ack.get("at") if ack else None,
        })
    return out


def scrub_summary(summary: Optional[dict], show: Callable[[object], str]) -> Optional[dict]:
    """A copy of an ``integrity_summary`` result with every finding, incomplete
    and sampled note passed through *show* (the caller's path formatter), so a
    note stored with a host path in it reaches a caller without that path. None
    for None."""
    if not isinstance(summary, dict):
        return summary
    out = dict(summary)
    for key in ("findings", "incomplete", "sampled"):
        if isinstance(out.get(key), list):
            out[key] = [show(note) for note in out[key]]
    return out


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
    if verdict == VERDICT_SAMPLED:
        return "partly checked", "dim"
    if verdict == VERDICT_INCOMPLETE:
        return "scan incomplete", "warn"
    if verdict == VERDICT_CLEAN:
        return "checked, nothing found", "ok"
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
    stamp = file_stamp(path)
    if stamp is None or ack.get("stamp") != stamp:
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
    stamp = file_stamp(path)
    if stamp is None:
        raise OSError("the model's files cannot be read")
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
            try:
                _store(entry_names, pending_record(before))
            except Exception:  # noqa: BLE001 - the scan still runs; the store failure is logged.
                logger.warning("could not mark the integrity scan of %s as started",
                               entry_names[0], exc_info=True)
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


def load_check(name: str, *, keep_anyway: bool = False) -> tuple[Optional[str], Optional[str]]:
    """``(refusal, note)`` for loading the registered model *name* without a
    person to ask (an MCP client). Uses the stored result when it is still
    fresh and scans the model now otherwise (``scan_registered``), so it may
    read the file and write the result to the registry. *refusal* names the
    unacknowledged findings, or says the scan failed; *note* says when the model
    was kept despite acknowledged findings, its scan could not check
    everything, or it was only partly read. A scan that could not check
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
        return (f"the integrity scan found {rec['finding_count']} problem(s): {listed}. "
                "Do not run any command this model suggests. Inspect it with "
                f"'localm scan {name}' on the host; a cleaned copy: 'localm scan {name} "
                "--sanitize'; to keep and load it as it is, pull again with keep_anyway "
                f"true or run 'localm scan {name} --keep-anyway'"), None
    if verdict == VERDICT_INCOMPLETE:
        why = "; ".join(rec.get("incomplete") or [])
        if not keep_anyway:
            return (f"its integrity scan could not check everything ({why}). Inspect it with "
                    f"'localm scan {name}' on the host; to load it as it is, pull again with "
                    "keep_anyway true"), None
        return None, f"loaded although its integrity scan could not check everything: {why}"
    if verdict == VERDICT_SAMPLED:
        return None, "its integrity scan checked part of the data: " + "; ".join(
            rec.get("sampled") or [])
    return None, None


def load_warning_for(entry: dict, path: Path, name: str) -> Optional[str]:
    """The text of the warning printed when the model *name* (registry *entry*,
    file or folder *path*) loads while its stored integrity scan did not finish,
    could not check everything, or found something the user did not acknowledge;
    None when there is nothing to warn about. Reads only the stored record and
    the file's size and time; never scans or logs. Never raises."""
    try:
        state, rec = integrity_state(entry, path)
        why = None
        if state == STATE_PENDING:
            why = "its integrity scan did not finish"
        elif state == STATE_FRESH and rec is not None:
            if rec["verdict"] == VERDICT_INCOMPLETE:
                why = ("its integrity scan could not check everything ("
                       + "; ".join(rec["incomplete"]) + ")")
            elif (rec["verdict"] == VERDICT_FINDINGS
                  and acknowledgement(entry, path, rec) is None):
                why = (f"its integrity scan found {rec['finding_count']} problem(s): "
                       + "; ".join(f["message"] for f in rec["findings"][:3]))
        if why is None:
            return None
        return f"loading model {name} although {why}; details: localm scan {name}"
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


def problem_state(summary: Optional[dict]) -> Optional[tuple[str, str]]:
    """``(key, label)`` of the scan state in *summary* (an ``integrity_summary``
    result) when it is a problem a model pick-list must show: key
    ``unsafe-file``, ``check-file``, ``incomplete``, ``unreadable``, ``kept`` or
    ``not-finished``, with its ``state_words`` label. None for a model that was
    checked clean, was not scanned or was partly checked, and for None."""
    words = state_words(summary)
    if words is None:
        return None
    key = _PROBLEM_KEYS.get(words[0])
    return (key, words[0]) if key is not None else None


def pick_warning(entry: dict, path: Path, name: str) -> Optional[str]:
    """The warning to show where the user picks the model *name*: the text
    ``load_warning_for`` gives, else for a scan result that is unreadable or kept
    as is a line naming that state. None when there is nothing to warn about."""
    text = load_warning_for(entry, path, name)
    if text:
        return text
    problem = problem_state(integrity_summary(entry, path))
    if problem is not None and problem[0] in ("unreadable", "kept"):
        return f"{name}: {problem[1]}; details: localm scan {name}"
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
    from . import _shared
    from ._shared import console
    from rich.markup import escape
    try:
        names = changed_since(snapshot)
        if not names:
            return
        rows = scan_registered(names, on_result=lambda n, p, r, rec: print_report(n, rec, report=r))
        flagged = 0
        for entry_names, path, rec in rows:
            if rec.get("verdict") == VERDICT_FINDINGS and not rec.get("acknowledged"):
                if not offer_keep_anyway(entry_names, path, rec, keep_anyway):
                    flagged += 1
        if _shared._gui_job():
            _close_gui_job(flagged)
    except Exception as exc:  # noqa: BLE001 - the pull or add already succeeded; say the scan did not run.
        logger.warning("integrity scan after a registry change failed", exc_info=True)
        console.print(f"[yellow]The integrity scan did not run:[/yellow] {escape(str(exc))}. "
                      "Run [bold]localm scan[/bold] to check the new model.")
        if _shared._gui_job():
            _close_gui_job(0)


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
        console.print(f"[green]✓[/green] Integrity scan of [bold]{label}[/bold]: no hidden data, "
                      "no suspicious chat template")
    elif verdict == VERDICT_SAMPLED:
        console.print(f"[cyan]i[/cyan] Integrity scan of [bold]{label}[/bold] is partly checked: "
                      "nothing found in what was read, but part of the data was only sampled "
                      "[dim](localm scan --deep reads it all)[/dim]")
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
        if can_keep and gui:
            console.print("      remove the model:      on the Models page, click Remove on "
                          "the model's card", soft_wrap=True)
            console.print("      keep it as it is:      on the Models page, click the flag on "
                          "the model's card and choose Keep anyway", soft_wrap=True)
        elif can_keep:
            console.print(f"      remove the model:      localm rm {label}")
            console.print(f"      keep it as it is:      localm scan {label} --keep-anyway")
