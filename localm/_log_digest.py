# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a bug-report-ready digest of a localm debug log.

This module:
  * Groups raw lines into RECORDS - a line matching the standard
    ``TIMESTAMP LEVEL NAME: message`` format starts a new record; anything
    that does not match (a traceback frame, a wrapped message) is a
    CONTINUATION of the previous record, so a Python exception's full frames
    travel with the line that logged it.
  * Keeps EVERY WARNING/ERROR/CRITICAL record (or one containing a raw
    traceback, or an unleveled continuation line that reads as a crash -
    see _CONTINUATION_ERROR_SIGNAL_RE) from the whole file, not just the
    most recent one. This also covers raw native (ggml/CUDA/HIP) stderr,
    which debuglog.py appends into the log file with no
    "TIMESTAMP LEVEL NAME:" prefix of its own and so always lands as a
    continuation of whatever benign record precedes it.
  * Collapses a run of 3+ consecutive BENIGN records that are near-duplicates
    END TO END - same level/logger and EVERY line's text with the numbers
    masked out, continuation lines included (see record_template) - into one
    line plus a repeat count. The survivor keeps ALL of its own lines.
  * If the digest is still over the size budget, trims from the OLDEST
    benign content first and never drops an error record silently - when
    even that is not enough it states how many earlier errors were omitted.
  * Drops chat content BEFORE anything else touches it, so it can never
    survive collapsing, budget fitting, or being promoted to an ERROR record by
    its own text. debuglog.log_content writes it to the CONTENT_LOGGER with
    every further line prefixed CONTENT_LINE_PREFIX, so exactly those lines go
    (withhold_content) and every other line stays. A log written by an older
    version has no such label: there a record is known by the wording of its
    line (_CONTENT_MARKER_RES) and everything after it is distrusted
    (_drop_content_records).
  * Collapses a long RUN of near-duplicate lines WITHIN one benign record's
    own continuation lines, not just across records. Raw native (ggml/CUDA/
    HIP) stderr has no "TIMESTAMP LEVEL NAME:" prefix of its own, so a long
    stretch of it always glues onto ONE record as its continuation lines
    (see parse_records), and one giant record is never a "run" of 3+ near-
    duplicate RECORDS for the record-level collapse above to fold. See
    _collapse_line_runs.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional, TypedDict


class LogRecord(TypedDict):
    level: str      # "" when the record did not start with a recognized header
    logger: str
    lines: list[str]


# The logger group excludes whitespace from its first character as well as the
# colon, so the two quantifiers cannot both claim the same run of spaces. That
# keeps matching linear on a long space run with no following colon. A logger
# name never begins with a space.
_LOG_LINE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} (\w+)\s+([^:\s][^:]*): (.*)$"
)
_NUMERIC_RE = re.compile(r"\d+(?:\.\d+)?")
_ERROR_LEVELS = frozenset({"WARNING", "ERROR", "CRITICAL"})
_TRACEBACK_MARKER = "Traceback (most recent call last)"

# Raw native (ggml/CUDA/HIP) stderr is appended to the debug log with no
# "TIMESTAMP LEVEL NAME:" prefix, so parse_records() attaches it as a
# continuation of the preceding record, usually a routine DEBUG poll. This is a
# broader net alongside the exact traceback marker, so a crash line carrying no
# traceback marker is not collapsed away as a benign near-duplicate.
_CONTINUATION_ERROR_SIGNAL_RE = re.compile(
    r"\b(?:error|exception|fatal|crash(?:ed)?|segfault|segmentation fault|"
    r"core dumped|assert(?:ion)?\s+fail\w*|panic|abort(?:ed)?|"
    r"out of memory|failed to allocate|failed to initialize)\b",
    re.IGNORECASE,
)

# A run shorter than this is left expanded.
_MIN_RUN_TO_COLLAPSE = 3

# The logger every chat-content record is written to, and the prefix of every
# line of such a record after its first.
CONTENT_LOGGER = "localm.content"
CONTENT_LINE_PREFIX = "  |> "

# llama.cpp's lazy-grammar trace with its generated text, as older versions
# wrote it (a line with no header of its own). The group names the record.
_GRAMMAR_TRACE_RE = re.compile(
    r"^Grammar (?:(?P<awaiting>still awaiting trigger after token -?\d+ \(`)"
    r"|(?P<token>triggered on token -?\d+ \(`)"
    r"|(?P<regex>triggered on regex: \x27))")
# What ends the one token an awaiting or token record holds.
_TRACE_CLOSER = "`)"
# Most further lines one awaiting record is taken to have.
_GRAMMAR_TRACE_MAX_LINES = 64
# A line llama.cpp, ggml or the runtime prints on its own account, which ends a
# trace record.
_NATIVE_LINE_RE = re.compile(
    r"^(?:ggml|llama|gguf|sched|load|decode)\w*:|GGML_ASSERT|CUDA error|^Windows fatal exception")
# The start of the text a regex trigger on a tool call holds: llama.cpp prints
# from the trigger's match on.
_TOOL_CALL_OPEN = "<tool_call>"

# The wording of the content lines in a log written without CONTENT_LOGGER. A
# record matching any of these is dropped whole in build_digest, before
# collapsing or error-promotion. Each pattern anchors to a write site's stable
# prefix, not to prose content.
_CONTENT_MARKER_RES = (
    # llama.py's _decode_stream() logs "raw model output:" and the reply. The
    # reply rides in as unleveled continuation lines, so anchoring to
    # end-of-line is exact.
    re.compile(r"raw model output:\s*$"),
    # memory/store.py's _embed_one(): the content-bearing branch logs
    # "memory embed_one failed for %r: %s" with the snippet inline. Its
    # privacy-mode sibling logs a different, content-free message.
    re.compile(r"\bmemory embed_one failed for "),
    # jobs/webtool.py's scheduled web-tool loop: the content-bearing branch logs
    # "jobs web tool: %s %s" (tool name plus the model-derived args dict); the
    # privacy-mode sibling logs the tool name alone. Matched structurally.
    re.compile(r"\bjobs web tool: \S+ \{"),
    re.compile(r"\bjobs web tools: \[\("),
    # http_server.py's _log_assembled_prompt(): "assembled chat prompt (%d
    # message(s)):\n%s" - the count is on the header line, the messages ride
    # in as continuation lines below it.
    re.compile(r"assembled chat prompt \(\d+ message\(s\)\):\s*$"),
    # The same function's raw /v1/completions form: "raw completion prompt (%d
    # character(s), no chat template):\n%s".
    re.compile(r"raw completion prompt \(\d+ character\(s\), no chat template\):\s*$"),
    # http_server.py's _log_chat_reply(): "chat completion reply (finish_reason=%s):\n%s".
    re.compile(r"chat completion reply \(finish_reason=\S+\):\s*$"),
    # memory/plug.py's consolidation prompt and response logs.
    re.compile(r"\bmemory (?:auto-)?consolidate (?:prompt|response):\s*$"),
    # memory/consolidate.py's candidate evaluation and decision debug logs.
    re.compile(r"\bmemory consolidation: (?:evaluating candidate \[\d+/\d+\]: |decision for )"),
    # rag/plug.py's _log_progress(): the content-bearing branch logs
    # "rag index: <line>" with the indexed document's name or path; the
    # WARNING degrade lines use the prefix "rag index degrade: ", which this
    # does not match.
    re.compile(r"\brag index: "),
    # rag/extract.py's _archive_identity_debug(): the content-bearing branch
    # logs "rag extract identity: <document or archive member detail>"; the
    # WARNING sibling for the same event never uses this prefix.
    re.compile(r"\brag extract identity: "),
)


def _without_grammar_trace(lines: list[str]) -> tuple[list[str], int]:
    """*lines* without the lazy-grammar trace records that carry generated text,
    and how many records went.

    An awaiting record runs to the line that closes its token, and so does a
    regex-triggered one that starts at a tool call (its closer is a quote); a
    token-triggered one to the first closer, and what llama.cpp prints after it
    on that line is kept. Any other regex-triggered record can hold much
    generated text, closers included, so it runs on until a technical line. A
    log header, a traceback or a line of llama.cpp's own ends every record and
    is kept."""
    kept: list[str] = []
    records, further = 0, 0
    inside: Optional[str] = None
    for line in lines:
        if inside is not None:
            further += 1
            if (_LOG_LINE_RE.match(line) or _TRACEBACK_MARKER in line
                    or _NATIVE_LINE_RE.search(line)):
                inside = None
            elif inside == "regex":
                continue
            elif inside == "token":
                at = line.find(_TRACE_CLOSER)
                if at < 0:
                    continue
                inside, line = None, line[at + len(_TRACE_CLOSER):]
                if not line:
                    continue
            else:
                closer = "'" if inside == "call" else _TRACE_CLOSER
                if line.endswith(closer) or further >= _GRAMMAR_TRACE_MAX_LINES:
                    inside = None
                continue
        while True:
            m = _GRAMMAR_TRACE_RE.match(line)
            if not m:
                kept.append(line)
                break
            records += 1
            further = 0
            inside = m.lastgroup
            payload = line[m.end():]
            if inside == "regex" and payload.startswith(_TOOL_CALL_OPEN):
                inside = "call"
            if ((inside == "awaiting" and payload.endswith(_TRACE_CLOSER))
                    or (inside == "call" and payload.endswith("'"))):
                inside = None
            if inside != "token" or _TRACE_CLOSER not in payload:
                break
            inside, line = None, payload.split(_TRACE_CLOSER, 1)[1]
            if not line:
                break
    return kept, records


def _content_line(line: str) -> bool:
    if line.startswith(CONTENT_LINE_PREFIX):
        return True
    m = _LOG_LINE_RE.match(line)
    return bool(m) and m.group(2) == CONTENT_LOGGER


def withhold_content(entries: list[str]) -> list[str]:
    """*entries* (log lines, or activity-buffer entries of one or more lines)
    without the lines of CONTENT_LOGGER records. An entry left with no line is
    dropped."""
    kept = []
    for entry in entries:
        lines = [ln for ln in entry.split("\n") if not _content_line(ln)]
        if lines:
            kept.append("\n".join(lines))
    return kept


def is_content_record(rec: LogRecord) -> bool:
    """True when *rec*'s header line is one of the known debug_content_enabled()
    writes (see _CONTENT_MARKER_RES) - i.e. it carries chat content and must
    never appear in a bug report, regardless of its level or how it would
    otherwise be collapsed. Only the header line is checked; every marked
    write site puts its marker on lines[0]."""
    if not rec["lines"]:
        return False
    header = rec["lines"][0]
    return any(p.search(header) for p in _CONTENT_MARKER_RES)


def parse_records(text: str) -> list[LogRecord]:
    """Group raw log lines into records (see module docstring)."""
    records: list[LogRecord] = []
    for line in text.splitlines():
        m = _LOG_LINE_RE.match(line)
        if m:
            records.append({"level": m.group(1).upper(), "logger": m.group(2),
                            "lines": [line]})
        elif records:
            records[-1]["lines"].append(line)
        else:
            # The file (or a truncated tail) starts mid-record - keep the raw
            # line as its own record rather than silently dropping it.
            records.append({"level": "", "logger": "", "lines": [line]})
    return records


def _unleveled_lines(rec: LogRecord) -> list[str]:
    """The lines of *rec* that never went through the "TIMESTAMP LEVEL NAME:"
    header check - i.e. the ones is_error_record cannot trust rec["level"] to
    have already judged. When the record itself has no recognized header
    (rec["level"] == ""), that covers every line, including lines[0] (see
    parse_records' "file starts mid-record" branch). Otherwise it is every
    CONTINUATION line glued on after the trusted header, lines[1:]."""
    return rec["lines"] if not rec["level"] else rec["lines"][1:]


def is_error_record(rec: LogRecord) -> bool:
    """True for a WARNING+ record, or one carrying a raw traceback or other
    native-crash signal text in an unleveled line (a native ggml/CUDA crash or
    a print()'d exception can land in the log with no leveled prefix line of
    its own - see _CONTINUATION_ERROR_SIGNAL_RE)."""
    if rec["level"] in _ERROR_LEVELS:
        return True
    return any(_TRACEBACK_MARKER in ln or _CONTINUATION_ERROR_SIGNAL_RE.search(ln)
               for ln in _unleveled_lines(rec))


def record_template(rec: LogRecord) -> str:
    """A near-duplicate key: level + logger + EVERY line's text (numbers
    masked out), so timestamps/latencies/counts that differ run to run do not
    stop two otherwise-identical records from collapsing together.

    Keyed on the whole record, not just lines[0], so records only collapse when
    they are near-duplicates END TO END. The "\\x1e" join separator stops two
    different line splits from concatenating to the same key.

    TRADE-OFF: numbers are masked in continuation lines too, so two records
    whose only difference is a number collapse together - e.g. "native worker
    exit code 137" and "...139" (on POSIX, 128 + SIGKILL and 128 + SIGSEGV)
    mask to the same template. The survivor keeps its own real line, so one
    instance's exact number always survives; the DISTINCTION does not. To keep
    a native diagnostic value always distinguishable, widen
    _CONTINUATION_ERROR_SIGNAL_RE so the record is promoted to an error and
    kept verbatim, rather than weakening masking here."""
    lines = rec["lines"]
    first = lines[0]
    m = _LOG_LINE_RE.match(first)
    body = m.group(3) if m else first
    masked = [_NUMERIC_RE.sub("#", body)] + [_NUMERIC_RE.sub("#", ln) for ln in lines[1:]]
    return f"{rec['level']}|{rec['logger']}|" + "\x1e".join(masked)


def _record_timestamp(rec: LogRecord) -> str:
    return rec["lines"][0][:19]   # "YYYY-MM-DD HH:MM:SS" prefix, or "" if absent


# Seconds a record's header timestamp may lie before the content record's and
# still count as in order.
_TIMESTAMP_SKEW_S = 1.0


def _record_epoch(rec: LogRecord) -> Optional[float]:
    """Seconds since the epoch (naive local time, as logged) of *rec*'s header
    timestamp, or None when its first line carries no parseable one."""
    if not rec["level"]:
        return None
    try:
        return datetime.strptime(rec["lines"][0][:23],
                                 "%Y-%m-%d %H:%M:%S,%f").timestamp()
    except (ValueError, OverflowError, OSError):
        return None


# The header timestamp of every line shaped like _LOG_LINE_RE, in one pass.
def _collapse_line_runs(lines: list[str]) -> list[str]:
    """The line-level twin of collapse_records' record-level collapsing,
    applied WITHIN a single (already-grouped) benign record's own lines: a run
    of _MIN_RUN_TO_COLLAPSE+ consecutive near-duplicate lines (numbers masked,
    same as record_template) collapses to the last of them plus a repeat
    count. A long run of unleveled native (ggml/CUDA/HIP) stderr - no
    "TIMESTAMP LEVEL NAME:" prefix of its own - always lands as CONTINUATION
    LINES of whatever record precedes it (see parse_records), so it is never a
    run of multiple RECORDS for collapse_records itself to fold."""
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        tmpl = _NUMERIC_RE.sub("#", lines[i])
        j = i + 1
        while j < n and _NUMERIC_RE.sub("#", lines[j]) == tmpl:
            j += 1
        run_len = j - i
        if run_len >= _MIN_RUN_TO_COLLAPSE:
            out.append(f"{lines[j - 1]}  (repeated {run_len}x)")
        else:
            out.extend(lines[i:j])
        i = j
    return out


def collapse_records(records: list[LogRecord]) -> list[str]:
    """Render *records* to lines: every error record kept verbatim; a run of
    _MIN_RUN_TO_COLLAPSE+ consecutive near-duplicate BENIGN records (now
    matched on their FULL content via record_template, continuation lines
    included - see its docstring) collapses into the survivor's own lines in
    full, plus a repeat count and timespan on the last of them.

    Multi-line (continuation-carrying) records DO take part in collapsing:
    record_template hashes every line, so records only collapse when they are
    near-duplicates END TO END, and the survivor below keeps ALL of its own
    lines rather than only lines[0]."""
    out: list[str] = []
    i, n = 0, len(records)
    while i < n:
        rec = records[i]
        if is_error_record(rec):
            # Collapse REPEATED lines within this record's own body - not the
            # record itself, and never a different record's lines. An error
            # record with genuinely distinct lines (one header plus a few
            # different traceback frames) has no run to collapse and passes
            # through unchanged; only a run of _MIN_RUN_TO_COLLAPSE+
            # near-duplicate CONSECUTIVE lines folds, and the header plus one
            # real instance of every repeated line still survive.
            out.extend(_collapse_line_runs(rec["lines"]))
            i += 1
            continue
        tmpl = record_template(rec)
        j = i + 1
        while (j < n and not is_error_record(records[j])
               and record_template(records[j]) == tmpl):
            j += 1
        run_len = j - i
        if run_len >= _MIN_RUN_TO_COLLAPSE:
            first_ts = _record_timestamp(records[i])
            last_ts = _record_timestamp(records[j - 1])
            span = f"{first_ts} .. {last_ts}" if first_ts and last_ts else f"x{run_len}"
            survivor = _collapse_line_runs(records[j - 1]["lines"])
            out.extend(survivor[:-1])
            out.append(f"{survivor[-1]}  (repeated {run_len}x, {span})")
        else:
            for k in range(i, j):
                out.extend(_collapse_line_runs(records[k]["lines"]))
        i = j
    return out


def _drop_content_records(
        records: list[LogRecord]) -> tuple[list[LogRecord], int]:
    """Remove every content record (is_content_record) AND everything that
    follows one until we are confident we have resynchronized to genuine
    operational logging - BEFORE anything else touches *records*.

    A content-marker match on a record's OWN header is not sufficient by
    itself. debuglog.py's writer is a stock logging.FileHandler with no
    boundary marker between records, so parse_records has no way to know a
    multi-line debug_content_enabled() write's true extent: if the model's
    OWN reply text contains a line shaped like localm's log header
    ("TIMESTAMP LEVEL name: message"), parse_records starts a NEW record right
    there, and that fragment's header matches none of _CONTENT_MARKER_RES.

    So once a content marker fires, every record after it is ALSO dropped -
    regardless of its own claimed level, which is as forgeable as any other
    line - until a run of _MIN_RUN_TO_COLLAPSE (3) CONSECUTIVE, mutually
    near-duplicate (matching record_template()) records appears, each stamped
    no earlier than the latest content record's own timestamp minus
    _TIMESTAMP_SKEW_S. A log pasted into the content was written before the
    content record, so its lines can never start a resync. Content that
    forges 3 back-to-back near-duplicate header lines stamped at or after the
    marker, with nothing else in between, is the residual, accepted risk.

    Returns (kept, count_dropped)."""
    kept: list[LogRecord] = []
    dropped = 0
    tainted = False
    floor: Optional[float] = None
    i, n = 0, len(records)

    def _stamped_after_floor(r: LogRecord) -> bool:
        if floor is None:
            return True
        ts = _record_epoch(r)
        return ts is not None and ts >= floor

    while i < n:
        rec = records[i]
        if is_content_record(rec):
            tainted = True
            ts = _record_epoch(rec)
            floor = None if ts is None else ts - _TIMESTAMP_SKEW_S
            dropped += 1
            i += 1
            continue
        if tainted:
            if not _stamped_after_floor(rec):
                dropped += 1
                i += 1
                continue
            tmpl = record_template(rec)
            j = i + 1
            while (j < n and not is_content_record(records[j])
                   and record_template(records[j]) == tmpl
                   and _stamped_after_floor(records[j])):
                j += 1
            run_len = j - i
            if run_len >= _MIN_RUN_TO_COLLAPSE:
                tainted = False
                kept.extend(records[i:j])
            else:
                dropped += run_len
            i = j
            continue
        kept.append(rec)
        i += 1
    return kept, dropped


def _content_withheld_notice(n: int) -> str:
    """The "N debug record(s) withheld" disclosure. Placed FIRST when present, so
    it survives the front-anchored truncation build_report applies on top of this
    digest."""
    return (f"... ({n} debug record(s) withheld - chat content is never "
            "included in a bug report) ...")


def build_digest(text: str, *, max_chars: int = 6000, collapse: bool = True) -> str:
    """The full pipeline: parse -> drop chat-content records (and everything
    until resync, see _drop_content_records) -> collapse near-duplicate
    benign runs -> keep every error in full -> fit *max_chars*, trimming
    benign content first and never silently dropping an error. Never raises
    (returns "" on any unexpected failure, matching the caller's existing
    best-effort contract)."""
    try:
        lines = text.splitlines()
        unlabelled = withhold_content(lines)
        labelled = sum(1 for ln in lines
                       if _content_line(ln) and not ln.startswith(CONTENT_LINE_PREFIX))
        unlabelled, traced = _without_grammar_trace(unlabelled)
        labelled += traced
        records = parse_records("\n".join(unlabelled))
        if not records:
            return _content_withheld_notice(labelled) if labelled else ""
        records, withheld = _drop_content_records(
            records)
        withheld += labelled
        notice = _content_withheld_notice(withheld) if withheld else ""
        if not records:
            return notice
        lines = (collapse_records(records) if collapse
                 else [line for record in records for line in record["lines"]])
        digest = "\n".join(lines).strip()
        full = "\n".join(p for p in (notice, digest) if p).strip()
        if len(full) <= max_chars:
            return full
        if collapse:
            return _fit_budget(records, max_chars, content_notice=notice)
        errors = sum(len(line) + 1 for r in records if is_error_record(r) for line in r["lines"])
        if errors > max_chars:
            # Repeated lines are shown once, so that no different error is left out.
            folded = "\n".join(p for p in (notice, "\n".join(collapse_records(records))) if p)
            if len(folded) <= max_chars:
                return folded
        return _without_oldest(records, max_chars, content_notice=notice)
    except Exception:
        return ""


def _left_out_notice(n: int, every_error: bool) -> str:
    kept = " Every error is kept." if every_error else ""
    return f"... ({n} older log lines are not shown and are not sent.{kept}) ..."


def _newest_lines(lines: list, room: int, *, cut: bool) -> list:
    """The last of *lines* that fit *room* characters with their line ends; with
    *cut*, the end of the last line when not even that line fits."""
    kept: list = []
    for line in reversed(lines):
        if len(line) + 1 > room:
            if cut and not kept and room > 1:
                kept.append(line[1 - room:])
            break
        kept.append(line)
        room -= len(line) + 1
    return kept[::-1]


def _without_oldest(records: list[LogRecord], max_chars: int, *,
                    content_notice: str = "") -> str:
    """*records* uncollapsed and in order without the oldest routine lines, so
    that the text fits *max_chars*; a first line says how many were left out.
    When the errors alone do not fit, only the most recent errors stay."""
    total = sum(len(r["lines"]) for r in records)
    room = max_chars - len(_left_out_notice(total, True)) - len(content_notice) - 2
    errors = {i for i, r in enumerate(records) if is_error_record(r)}
    sizes = [sum(len(line) + 1 for line in r["lines"]) for r in records]
    room -= sum(sizes[i] for i in errors)
    if room < 0:
        fitted = _fit_budget(records, max_chars - len(_left_out_notice(total, True)) - 1,
                             content_notice=content_notice)
        lost = "omitted for space" in fitted or _TRUNCATED_MARK in fitted
        shown = sum(1 for line in fitted.split("\n") if line and not line.startswith("... ("))
        return f"{_left_out_notice(total - shown, not lost)}\n{fitted}"
    keep = {i: records[i]["lines"] for i in errors}
    for i in range(len(records) - 1, -1, -1):
        if i in errors:
            continue
        if sizes[i] > room:
            newest = _newest_lines(records[i]["lines"], room, cut=len(keep) == len(errors))
            if newest:
                keep[i] = newest
            break
        room -= sizes[i]
        keep[i] = records[i]["lines"]
    lines = [line for i in sorted(keep) for line in keep[i]]
    dropped = total - len(lines)
    head = [content_notice] if content_notice else []
    return "\n".join([*head, _left_out_notice(dropped, True), *lines]).strip()


# Marker for an error kept only in part (see _fit_budget).
_TRUNCATED_MARK = ("... (this error was truncated for space - its start is in "
                   "the full log file) ...\n")
# Below this much room for actual error text, a tail is too small to be worth
# anything; fall back to declaring the error omitted instead.
_MIN_ERROR_TAIL = 40


def _fit_budget(records: list[LogRecord], max_chars: int, *,
                content_notice: str = "") -> str:
    """Re-render, this time dropping benign (collapsed or not) lines from the
    FRONT first - oldest activity goes first, errors are never touched -
    until it fits. If the errors alone still exceed the budget, keep the
    MOST RECENT ones (most actionable) and say plainly how many earlier
    errors were omitted.

    The most recent error is kept even when it ALONE exceeds the budget, cut down
    to its tail and marked as truncated.

    *content_notice*, when non-empty, is the "N debug record(s) withheld"
    disclosure from build_digest - already-dropped content records never
    reach *records* here, but the budget must still leave room for the
    notice itself so it is never the thing trimmed away."""
    reserved = len(content_notice) + 1 if content_notice else 0
    budget = max_chars - reserved
    error_idxs = [i for i, r in enumerate(records) if is_error_record(r)]
    error_blocks = ["\n".join(records[i]["lines"]) for i in error_idxs]
    errors_text = "\n".join(error_blocks)

    if len(errors_text) <= budget:
        # Errors fit; add back as much collapsed benign context as the
        # remaining budget allows, most-recent-first (drop the oldest first).
        errors = set(error_idxs)
        benign_lines = collapse_records(
            [r for i, r in enumerate(records) if i not in errors])
        budget_left = budget - len(errors_text) - 2
        kept: list[str] = []
        for ln in reversed(benign_lines):
            if budget_left - len(ln) - 1 < 0:
                break
            kept.append(ln)
            budget_left -= len(ln) + 1
        kept.reverse()
        parts = [content_notice] if content_notice else []
        if kept:
            parts.append("\n".join(kept))
        parts.append(errors_text)
        return "\n".join(p for p in parts if p).strip()

    # Even the errors alone do not fit: keep the most recent ones (most
    # actionable) and say how many earlier ones were cut - never silent.
    kept_blocks: list[str] = []
    used = 0
    omitted = 0
    for block in reversed(error_blocks):
        room = budget - 80 - used - 1                 # leave space for the notice
        if len(block) <= room:
            kept_blocks.append(block)
            used += len(block) + 1
            continue
        if not kept_blocks and room > len(_TRUNCATED_MARK) + _MIN_ERROR_TAIL:
            # This is the MOST RECENT error and it does not fit whole. Keep its
            # TAIL: a traceback's innermost exception type+message, the one line
            # that names the failure, is at the END.
            tail = block[-(room - len(_TRUNCATED_MARK)):]
            kept_blocks.append(_TRUNCATED_MARK + tail)
            used += len(_TRUNCATED_MARK) + len(tail) + 1
            continue
        omitted += 1
    kept_blocks.reverse()
    omitted_notice = (f"... ({omitted} earlier error(s) omitted for space - see the "
                      "full log file) ..." if omitted else "")
    parts = [p for p in (content_notice, omitted_notice) if p]
    parts.append("\n".join(kept_blocks))
    return "\n".join(p for p in parts if p).strip()
