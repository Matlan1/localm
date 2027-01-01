# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rendering a report as markdown: its sections, the error detail, the browser
context, the footer, and the title.
"""

from __future__ import annotations

import traceback
from typing import Optional

from localm.bugreport._common import MAINTAINER_EMAIL
from localm.bugreport.attachments import report_section
from localm.bugreport.layout import FREEZE, LOG, Section, compose
from localm.bugreport.diagnostics import _localm_version, _ring_activity, collect_diagnostics
import localm.bugreport as _br
from localm import typedtext

# Characters of the crashed run's last activity a crash report shows.
_LAST_ACTIVITY_CHARS = 8_000


def short_title(text: str, limit: int = 120) -> str:
    """*text* cut to *limit* characters between two words, with "..." when it was
    cut."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    head = text[:limit - 3]
    if not text[limit - 3].isspace() and " " in head[limit // 2:]:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip(" ,;:(-") + "..."


def _format_error(error: Optional[BaseException]) -> str:
    if error is None:
        return ""
    tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    # Full scrub, not just home paths: an exception message can embed a
    # user-configured credentialed URL (a comfy_api_url / net_search_url /
    # remote server base with user:pass@) or a pasted token, and this traceback
    # ships in the uploaded "Error detail" body. _scrub_secrets adds the
    # url-creds and bearer/apikey strips the sibling log-tail already applies.
    tb = typedtext.clean_trace(_br._scrub_secrets(tb))
    return tb.strip()


def _kv_lines(d: dict) -> list:
    """Render a flat dict as ``- key: value`` markdown lines (stable order)."""
    lines = []
    for k, v in d.items():
        if isinstance(v, list):
            v = ", ".join(str(x) for x in v) if v else "(none)"
        elif isinstance(v, bool):
            v = "yes" if v else "no"
        lines.append(f"- {k}: {v}")
    return lines


def _app_state_lines(diag: dict) -> list:
    """The "what the app was doing" half of the report: loaded model, effective
    backend, session mode, debug state, and enabled plugins."""
    lines = []
    lm = diag.get("loaded_model") or {}
    if lm:
        loaded = "loaded" if lm.get("loaded") else "NOT loaded"
        line = f"- Model: {lm.get('model', '(unnamed)')} ({loaded})"
        if lm.get("backend"):
            line += f", backend {lm['backend']}"
        if lm.get("effective_ctx_max"):
            line += f", ctx<={lm['effective_ctx_max']}"
        lines.append(line)
    else:
        lines.append("- Model: (no engine loaded in this process)")
    if "session_mode" in diag:
        lines.append(f"- Session mode: {diag['session_mode']}")
    if "debug_mode" in diag:
        lines.append(f"- Debug logging: {'on' if diag['debug_mode'] else 'off'}")
    plugins = diag.get("enabled_plugins")
    if plugins is not None:
        lines.append(f"- Enabled plugins: {', '.join(plugins) if plugins else '(none)'}")
    return lines


def _environment_lines(diag: dict) -> list:
    """The "## Environment" lines: each collected diagnostics field under its
    label, in a fixed order, a list value joined with commas."""
    env_lines = []
    label = {
        "localm_version": "localm", "python": "Python", "platform": "OS",
        "machine": "Arch", "gpu_vendors": "GPU vendor(s)",
        "recommended_backend": "Recommended backend", "detect_source": "Detected via",
        "nvidia_gpu": "NVIDIA GPU", "nvidia_driver": "NVIDIA driver",
        "nvidia_smi_failed": "nvidia-smi failed with",
        "nvidia_cuda_capability": "Driver CUDA capability",
        "nvidia_compute_capability": "GPU compute capability",
        "nvidia_cuda_line": "Selected CUDA line", "nvidia_cuda_kept_off": "CUDA kept off by",
        "nvidia_gpus": "NVIDIA GPUs (nvidia-smi order)",
        "gpus": "GPUs",
        "native_runtime_provisioned": "Native runtime provisioned",
        "native_runtime_backend": "Native runtime backend",
        "native_runtime_requested": "Native runtime backend chosen",
        "native_runtime_requested_reason": "Why the chosen backend is not in use",
        "native_runtime_in_use": "Native runtime in use",
        "native_runtime_build": "Native runtime build",
        "native_runtime_adapted": "Native runtime adapted to",
        "native_runtime_pin": "Native runtime pinned to",
        "native_libs": "Native libraries", "operation": "Operation",
        "backend": "Backend (effective)", "requested_backend": "Backend (requested)",
        "with_cudart": "Fetched CUDA runtime bundle",
        "files_differing": "Files differing from the release",
    }
    for key, name in label.items():
        if key in diag:
            val = diag[key]
            if isinstance(val, list):
                val = ", ".join(str(x) for x in val) if val else "(none)"
            elif key == "files_differing":
                val = _files_differing_text(val)
            env_lines.append(f"- {name}: {val}")
    return env_lines


def _files_differing_text(counts) -> str:
    """The report line of the integrity check's counts (``integrity.report_counts``)."""
    if not isinstance(counts, dict):
        return str(counts)
    if counts.get("error"):
        return f"not checked ({counts['error']})"
    if not counts.get("checked"):
        return "not checked (this install has no list of its release's files)"
    n = (counts.get("differ", 0) + counts.get("missing", 0)
         + counts.get("runtime_differ", 0))
    return (f"{n} ({counts.get('differ', 0)} changed, {counts.get('missing', 0)} missing, "
            f"{counts.get('runtime_differ', 0)} native runtime); "
            f"{counts.get('kept', 0)} kept as the user's")


def _context_diagnostic_sections(context: Optional[dict]) -> list:
    """The report sections built from the crash diagnostics passed in
    *context*: the native fault trace, the process exit code, the run's log
    (or why it was not collected) and the server hang trace, each scrubbed."""
    sections = []
    # Crash diagnostics passed via context (e.g. recovered-crash reports, which
    # have no Python error object): a faulthandler native trace when one was
    # captured, and the crashed run's own log (the actionable bit when a
    # window-close/OS-kill left no trace).
    ctx = context or {}
    native = ctx.get("native_trace")
    if native:
        trace = _br._scrub_secrets(str(native))
        if ctx.get("native_trace_survived"):
            sections.append(Section("## Native fault trace", "\n".join((
                "```", trace, "```",
                "(the run went on after this fault, so it is not what ended it)"))))
        else:
            sections.append(Section("## Native fault trace", trace, fenced=True))
    module = ctx.get("native_module")
    if isinstance(module, dict):
        sections.append(Section("## Faulting module (recorded by Windows)",
                                _br._scrub_secrets(
                                    f"{module.get('module')} {module.get('version')}, offset "
                                    f"{module.get('offset')}, exception {module.get('code')}")))
    elif ctx.get("native_module_missing"):
        sections.append(Section(
            "## Faulting module (recorded by Windows)",
            f"(not collected: {_br._scrub_secrets(str(ctx['native_module_missing']))[:200]})"))
    crashed = "## Crashed thread (recorded by the system)"
    if ctx.get("crashed_thread"):
        sections.append(Section(crashed, _br._scrub_secrets("\n".join(ctx["crashed_thread"])),
                                fenced=True))
    elif ctx.get("crashed_thread_missing"):
        sections.append(Section(crashed, f"(not collected: {ctx['crashed_thread_missing']})"))
    prior_exit = ctx.get("prior_exit")
    if isinstance(prior_exit, dict) and isinstance(prior_exit.get("exit_code"), int):
        from localm._mp_spawn import describe_exit_code
        lines = [f"- Exit code: {describe_exit_code(prior_exit['exit_code'], posix=False)}"]
        if isinstance(prior_exit.get("watched_for_s"), (int, float)):
            lines.append(f"- Watched for: {prior_exit['watched_for_s']}s")
        sections.append(Section("## Process exit", "\n".join(lines)))
    tail = ctx.get("recent_log_tail")
    if tail:
        sections.append(Section("## Recent log (tail)", _br._scrub_secrets(str(tail)),
                                LOG, fenced=True))
    elif ctx.get("log_unavailable"):
        # Say the log could not be COLLECTED rather than rendering nothing: an
        # omitted section is indistinguishable from a clean run. The reason is
        # built path-free at its source - see _log_failure_reason - and scrubbed
        # again here like every other context-supplied string.
        sections.append(Section(
            "## Recent log (tail)",
            f"(not collected: {_br._scrub_secrets(str(ctx['log_unavailable']))[:200]})"))
    printed = ctx.get("update_output")
    if printed:
        title = "## Output of uv from the last update that failed"
        body, failure = _redacted(str(printed), "the output of uv")
        sections.append(Section(title, f"(not collected: {failure})") if failure
                        else Section(title, body, LOG, fenced=True))
    stall = "## Server stall (the server stopped answering)"
    hang = ctx.get("hang_traces")
    hang_text, hang_failure = _redacted(str(hang), "the stall text") if hang else ("", "")
    if hang_failure:
        sections.append(Section(stall, f"(not collected: {hang_failure})"))
    elif hang:
        sections.append(Section(stall, "\n".join((
            "The stall watch recorded this when the server froze: what it was "
            "doing, whether the process itself kept running, the memory, paging "
            "and GPU state of the PC, the log lines around it, and every thread's "
            "stack (the event loop thread first; idle threads in one line each):",
            "```", hang_text, "```")), FREEZE))
    elif ctx.get("hang_unavailable"):
        sections.append(Section(
            stall, f"(not collected: {_br._scrub_secrets(str(ctx['hang_unavailable']))[:200]})"))
    left_out = ctx.get("hang_left_out")
    if left_out:
        if not hang and not ctx.get("hang_unavailable"):
            sections.append(Section("## Freeze records left out", f"({left_out})"))
        else:
            sections[-1].text += f"\n({left_out})"
    return sections


def _last_activity_section(text: str) -> Section:
    """The section with the last activity *text* of the run a crash report is about."""
    title = "## Last activity of the run that crashed"
    if not text.strip():
        return Section(title, "(none was kept)")
    body, failure = _redacted(text, "the last activity")
    if failure:
        return Section(title, f"(not collected: {failure})")
    return Section(title, body[-_LAST_ACTIVITY_CHARS:], fenced=True)


def _redacted(text: str, what: str) -> tuple:
    """``(scrubbed, "")``, or ``("", reason)`` when ``_scrub_secrets`` raised:
    the reason names *what* and the exception type only, never the text, and the
    failure is logged. Never raises."""
    try:
        return _br._scrub_secrets(text), ""
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("bugreport: %s could not be redacted and is left out", what,
                       exc_info=True)
        return "", f"{what} could not be redacted ({type(e).__name__})"


def _source_lines(value) -> list:
    """The report lines of an ``add_source`` field: a list of text lines, or the
    ``{"error": ...}`` of a source that raised, which reads "(not collected: ...)"."""
    if isinstance(value, (list, tuple)):
        return [str(line) for line in value]
    if isinstance(value, dict) and "error" in value:
        return [f"(not collected: {value['error']})"]
    return [f"(not collected: unexpected {type(value).__name__} from the source)"]


#: What a report made by somebody else than the owner holds instead of the server's log.
LOG_NOT_INCLUDED = "The server's log is not included: only the owner's report carries it."


def build_sections(summary: str, reason: str = "",
                   error: Optional[BaseException] = None,
                   context: Optional[dict] = None) -> list:
    """The sections (``layout.Section``) of a report, scrubbed. With ``left_out_settings`` in
    *context* (a collection of config keys, for a report made by somebody else than the
    owner), those settings are left out, and in place of the server's log (recent activity,
    log tail, stall record) stands ``LOG_NOT_INCLUDED``."""
    # The user-typed summary/reason are the only report fields not otherwise
    # scrubbed; a home path (username) or pasted credential in them would ship
    # in the uploaded body - and, via the derived title, into a PUBLIC issue.
    # Scrubbed at this choke point so every caller (report_failure,
    # save_user_report) is covered. _scrub_secrets is idempotent and no-ops on
    # empty text.
    summary = _br._scrub_secrets(summary)
    reason = typedtext.clean(_br._scrub_secrets(reason))
    ctx = context or {}
    # A user-composed report (save_user_report/the GUI form) can supply these
    # three DISTINCT fields via context, the same threading pattern used for
    # native_trace/recent_log_tail/hang_traces (_context_diagnostic_sections)
    # and client below. Absent for every
    # automatic (crash/LocalmError) report, whose "What happened" renders as
    # summary+reason. Scrubbed here, at the same choke point as summary/reason
    # above.
    what_i_did = _br._scrub_secrets((ctx.get("what_i_did") or "").strip())
    what_i_expected = _br._scrub_secrets((ctx.get("what_i_expected") or "").strip())
    what_happened = _br._scrub_secrets((ctx.get("what_happened") or "").strip())
    diag = collect_diagnostics(context)
    err = _format_error(error)

    others = ctx.get("left_out_settings") is not None
    left_out = ctx.get("left_out_settings") or ()
    if "llama_runtime_pin" in left_out:
        diag.pop("native_runtime_pin", None)
    env_lines = _environment_lines(diag)

    sections = [
        Section(f"# localm bug report: {summary}", ""),
        Section("## What I was doing",
                what_i_did or "<!-- Please describe what you ran and what you expected. -->"),
    ]
    if what_i_expected:
        sections.append(Section("## What I expected", what_i_expected))
    if what_happened:
        happened_body = what_happened
    elif what_i_did:
        # A user-composed report (what_i_did present) that answered "what I was
        # doing" but skipped "what happened". summary is DERIVED from
        # what_happened-or-description upstream (save_user_report), so falling
        # back to it here would repeat what_i_did's own first line as a second
        # section; say plainly that this section was left blank instead.
        happened_body = "(not stated)"
    else:
        # No user-composed fields at all: an automatic crash/LocalmError
        # report, where there was never a separate "what happened" prompt -
        # summary/reason ARE the description of what happened, and this is the
        # report's ONLY account of it.
        happened_body = summary + ((f"\n\nReason: {reason}") if reason else "")
    sections.append(Section("## What happened", happened_body))
    attached = ctx.get("attachments")
    if attached:
        heading, *lines = report_section(attached)
        sections.append(Section(heading, "\n".join(lines)))
    sections += [
        Section("## App state", "\n".join(_app_state_lines(diag))),
        Section("## Environment",
                "\n".join(env_lines) if env_lines else "(could not collect environment)"),
    ]

    for field, title in (("system_state", "System state"),
                         ("server_activity", "What the server was doing")):
        if field in diag:
            body, failure = _redacted("\n".join(_source_lines(diag[field])),
                                      f"the {title.lower()} text")
            lines = [f"(not collected: {failure})"] if failure else body.split("\n")
            sections.append(Section(f"## {title} (when this report was made)",
                                    "\n".join(f"- {line}" for line in lines)))

    config_subset = {key: value for key, value in (diag.get("config_subset") or {}).items()
                     if key not in left_out}
    if config_subset:
        section = []
        if diag.get("config_unreadable"):
            # Say the file could not be READ rather than silently showing
            # defaults: without this line a corrupt config.json renders a
            # section byte-identical to a user with no config at all.
            section.append("(config.json exists but could not be read; the "
                           "values below are DEFAULTS, not the user's settings)")
        section.append("\n".join(_kv_lines(config_subset)))
        sections.append(Section("## Configuration (safe subset)", "\n".join(section)))
    deps = diag.get("dependencies") or {}
    if deps:
        sections.append(Section("## Dependencies", "\n".join(_kv_lines(deps))))

    if err:
        sections.append(Section("## Error detail", err, fenced=True))
    if not others:
        sections += _context_diagnostic_sections(context)

    # Always-on in-memory breadcrumbs (INFO+; no chat content) so even a non-debug
    # report shows what the app was doing right before the problem.
    ring = [] if others else _ring_activity()
    if others:
        sections.append(Section("## Server log", LOG_NOT_INCLUDED))
    elif ctx.get("prior_run"):
        sections.append(_last_activity_section(str(ctx.get("last_activity") or "")))
    elif ring:
        sections.append(Section("## Recent activity (in-memory log)",
                                _br._scrub_secrets("\n".join(ring[-80:]))[-4000:], fenced=True))

    # Browser/client context for a GUI-filed report (user agent, page, viewport,
    # and recent JS console errors). Already a plain dict from the GUI; scrubbed
    # for home paths defensively.
    client = ctx.get("client")
    if isinstance(client, dict) and client:
        sections.append(Section("## Browser / client", "\n".join(_client_lines(client))))
    return sections


def render_report(sections: list) -> str:
    """The report file of *sections*, with its closing edit note."""
    return "\n".join([compose(sections), "---", _report_footer(), ""])


def build_report(summary: str, reason: str = "",
                 error: Optional[BaseException] = None,
                 context: Optional[dict] = None) -> str:
    """Render an editable markdown bug report. The user owns it before sending."""
    return render_report(build_sections(summary, reason, error, context))


#: What a person can send besides a bug report. Each is the word in the saved
#: file's name and the ``type`` sent to the bug-report server.
FEEDBACK_KINDS = ("feedback", "suggestion")


def feedback_text(text: str) -> str:
    """*text* without byte order marks and surrounding whitespace; "" when nothing
    is left."""
    return (text or "").replace("\ufeff", "").strip()


def build_feedback(text: str, attachments=()) -> str:
    """Render feedback or a suggestion as editable markdown: the person's own text
    (scrubbed like a bug report's) under its first line as the heading, the
    ``## Attachments`` section of *attachments* (sanitised files, see
    ``attachments.report_section``) when there are any, the localm version and the
    edit note. No diagnostics, log, settings or browser context. Raises
    AttachmentRefused when the files cannot be sent."""
    text = _br._scrub_secrets(feedback_text(text))
    title = short_title(text.splitlines()[0]) if text else "feedback"
    section = [*report_section(attachments), ""] if attachments else []
    return "\n".join([
        f"# {title}", "", text, "", *section, f"localm {_localm_version()}", "",
        "---", _report_footer(), "",
    ])


def edited_feedback_text(markdown: str) -> str:
    """*markdown*, a feedback or suggestion text the person edited on review, as
    it is saved and sent: :func:`without_edit_note`, with secrets scrubbed like a
    bug report's; "" when nothing is left."""
    return _br._scrub_secrets(without_edit_note(markdown))


def without_edit_note(markdown: str) -> str:
    """*markdown* without byte order marks, surrounding whitespace and the edit
    note (a note line, with the ``---`` line and the blank lines around it,
    wherever it stands); "" when nothing is left. Never scrubs."""
    footer = _report_footer()
    notes = {footer, footer.replace("For the", "Sent to the", 1)}
    kept: list[str] = []
    for line in feedback_text(markdown).splitlines():
        if line.strip() in notes:
            while kept and not kept[-1].strip():
                kept.pop()
            if kept and kept[-1].strip() == "---":
                kept.pop()
                while kept and not kept[-1].strip():
                    kept.pop()
            continue
        kept.append(line)
    return feedback_text("\n".join(kept))


def build_feedback_edit(markdown: str) -> str:
    """Render *markdown*, an edited feedback or suggestion text, as the saved
    file: :func:`edited_feedback_text` and the edit note. The text keeps the
    person's own headings and lines; the issue title is its first ``# ``
    heading."""
    return "\n".join([edited_feedback_text(markdown), "", "---", _report_footer(), ""])


def _report_footer() -> str:
    """The in-app disclaimer build_report() appends: true for a human reading
    the saved file or a downloaded copy (they genuinely can still edit it),
    false the instant the SAME text is what actually got sent - see
    _strip_report_footer(), the single place that fact is acted on."""
    return (f"For the localm maintainer ({MAINTAINER_EMAIL}). "
            "You can edit anything above before sending.")


def _strip_report_footer(text: str) -> str:
    """Remove build_report()'s trailing edit-disclaimer block, if present.

    Called ONLY at the upload boundary (upload_report(), the single choke
    point every uploaded body flows through - the local saved file and the
    GUI's download-for-manual-send copy are UNCHANGED and keep the footer,
    since a human reading either of those genuinely can still edit before
    sending it themselves). Once a body is what actually got sent, "you can
    edit this before sending" is no longer true, and it re-publishes
    MAINTAINER_EMAIL into whatever the upload becomes (a PUBLIC GitHub issue).

    Exact-suffix match built from the SAME _report_footer() text
    build_report() appends, so the append site and the strip site cannot
    silently drift apart; a report saved by a version whose note began "Sent to
    the" is stripped too. Tolerates a missing trailing newline (a
    manually re-saved file); a body that never had the footer, or had it
    edited away, is returned unchanged - never raises."""
    footer = _report_footer()
    for known in (footer, footer.replace("For the", "Sent to the", 1)):
        for suffix in (f"\n\n---\n{known}\n", f"\n\n---\n{known}"):
            if text.endswith(suffix):
                return text[: -len(suffix)]
    return text


def report_for_review(text: str) -> str:
    """*text*, a saved report, as it would be uploaded: without the closing
    edit note that upload strips. For showing a report to review before it is
    sent; the saved file keeps the note."""
    return _strip_report_footer(text)


def _client_lines(client: dict) -> list:
    """Render the GUI-supplied browser context (user agent, page, viewport, recent
    console errors) for the report. All values are treated as untrusted text."""
    lines = []
    for field, label_ in (("userAgent", "User agent"), ("page", "Page"),
                          ("viewport", "Viewport"), ("appVersion", "GUI build")):
        val = client.get(field)
        if val:
            lines.append(f"- {label_}: {_br._scrub_secrets(str(val))[:300]}")
    console_errs = client.get("console")
    if isinstance(console_errs, list) and console_errs:
        rendered = "\n".join(_br._scrub_secrets(str(e)) for e in console_errs[-40:])
        lines += ["", "Recent browser console errors:", "```", rendered[-3000:], "```"]
    return lines


def report_title(summary: str, what_happened: str, description: str) -> str:
    """The final report/issue title: *summary* verbatim if the caller gave one
    explicitly, else derived from *what_happened* (a more useful issue title
    than "what I was doing"), falling back to *description* - first line
    only, cut between words to 120 chars (``short_title``), never empty.

    A standalone function (not inlined in save_user_report) so the ``localm
    bug-report`` CLI can compute the EXACT SAME title after the report is
    built, to hand to upload_report/offer_to_send, rather than re-deriving it
    with logic that could silently disagree with what the report itself
    says."""
    if not summary:
        title_source = what_happened or description
        summary = title_source.splitlines()[0] if title_source else ""
    return short_title(summary) or "user-reported issue"


_REPORT_H1_PREFIX = "# localm bug report:"


def report_title_from_markdown(text: str) -> str:
    """The title a saved report shows in its own H1 (``# localm bug report:
    <title>``), cut between words to 120 chars; the first ``# `` heading's text when it
    lacks that prefix; ``"user-reported issue"`` when there is no H1."""
    for line in (text or "").splitlines():
        if line.startswith(_REPORT_H1_PREFIX):
            title = line[len(_REPORT_H1_PREFIX):]
        elif line.startswith("# "):
            title = line[2:]
        else:
            continue
        return short_title(title) or "user-reported issue"
    return "user-reported issue"
