# SPDX-License-Identifier: AGPL-3.0-or-later
"""Saving a report under the data dir, and building and saving a
user-initiated report.
"""

from __future__ import annotations

import hashlib
import json
import string
import threading
from pathlib import Path
from typing import Callable, Collection, Optional, Sequence, TypeGuard

from localm.bugreport.attachments import (
    REPORT_MAX_CHARS, Attachment, AttachmentRefused, load_files, file_line, file_lines,
    remove_sidecar, save_sidecar, sidecar_dir)
from localm.bugreport.errors import LocalmError
from localm.bugreport.logs import (
    _recent_hang_traces_result, _recent_log_tail_result, hang_files_left_out,
)
from localm.bugreport.assembly import (
    FEEDBACK_KINDS, _strip_report_footer, build_feedback, build_feedback_edit, build_sections,
    render_report, report_title,
)
from localm.bugreport import layout
import localm.bugreport as _br


def _write_new(base: Path, when: str, text: str, kind: str = "bug") -> Path:
    """Write *text* to ``<kind>-<when>.md`` in *base*, or to ``<kind>-<when>-<n>.md``
    for the lowest n from 2 whose file does not exist yet; never replaces a
    file. Returns the path written."""
    n = 1
    while True:
        path = base / (f"{kind}-{when}.md" if n == 1 else f"{kind}-{when}-{n}.md")
        try:
            with open(path, "x", encoding="utf-8") as f:
                f.write(text)
            return path
        except FileExistsError:
            n += 1


def _layout_path(path: Path) -> Path:
    """Where the headings of the report at *path* are kept."""
    return path.with_suffix(".layout.json")


def split_for_upload(path: Optional[Path], text: str) -> tuple:
    """``(issue text, files)`` of the report *text* saved at *path*: the parts
    that go as files (``Attachment``) cut off by the headings localm kept when it
    built it. *text* as it is, and no files, when it kept none."""
    sections = None if path is None else report_sections(path, text)
    if sections is None:
        return text, []
    body, files = layout.upload_parts(sections)
    if not files and body.rstrip("\n") == _strip_report_footer(text).rstrip("\n"):
        return text, []
    return body.rstrip("\n"), [Attachment(name, "text", "text/plain", data, report_bytes_digest(data), 0,
                             "a part of the report") for name, data in files]


#: Said when the server cannot take the files and the whole text does not fit the issue.
PARTS_UNSUPPORTED_HINT = ("This bug-report server cannot take files. Remove the log and freeze "
                          "lists and send, or download the report and email it.")


#: Said when a report without known parts is longer than an issue holds.
TOO_LONG_HINT = ("The report is too long for one issue, so nothing was sent. Shorten the saved "
                 "file and send it again, or send it by email.")


def upload_saved_report(title: str, path: Optional[Path], text: str, files: Sequence = (), *,
                        url: Optional[str] = None, token: Optional[str] = None,
                        **send) -> dict:
    """Send the report *text* saved at *path* with the user's *files*; the parts
    ``split_for_upload`` cuts off go as further files. To a server that cannot
    take them, or that does not store one while the person added no file of their
    own, the whole text goes in the issue when it fits, and the result then
    carries ``inline`` True. *send* is passed to ``upload_report``, whose result is
    returned. Raises LocalmError (stage
    ``parts_unsupported``) when it does not fit, stage ``too_long`` for a longer
    text with no parts to cut off, and whatever ``upload_report`` raises."""
    issue_text, parts = split_for_upload(path, text)
    files = list(files)

    def _send(body: str, attached: list) -> dict:
        return _br.upload_report(title, body, url=url, token=token, attachments=attached, **send)

    if not parts:
        if layout.utf16_len(_strip_report_footer(issue_text)) > layout.ISSUE_CHARS:
            raise LocalmError("the report is too long for one issue",
                              reason="its parts could not be told apart",
                              stage="too_long", hint=TOO_LONG_HINT)
        return _send(issue_text, files)
    if not _br.server_cannot_take(len(files) + len(parts), url, token):
        try:
            return _send(issue_text, files + parts)
        except LocalmError as e:
            if not (e.stage == "attachments_unsupported"
                    or e.stage in ("attachment_rejected", "attachments_full") and not files):
                raise
    if layout.utf16_len(_strip_report_footer(text)) <= layout.ISSUE_CHARS:
        sent = _send(text, files)
        return {**sent, "inline": True} if isinstance(sent, dict) else sent
    raise LocalmError("the bug-report server cannot take files",
                      reason="the report does not fit the issue without them",
                      stage="parts_unsupported", hint=PARTS_UNSUPPORTED_HINT)


def report_sections(path: Path, text: str) -> Optional[list]:
    """The sections of the report *text* saved at *path*, or None when localm kept
    no headings for it."""
    try:
        kept = json.loads(_layout_path(path).read_text(encoding="utf-8"))
        return layout.split(layout.repair(_strip_report_footer(text), kept), kept) or None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as e:
        from localm.debuglog import logger
        logger.warning("bug report: the headings of %s could not be read (%s), so it is one "
                       "text", path.name, type(e).__name__)
        return None


def save_edited_report(filename: str, texts: list, *,
                       scrub: Optional[Callable[[str], str]] = None,
                       changed: Optional[list] = None) -> Optional[Path]:
    """Save the saved report *filename* again with *texts* as its section texts,
    in order, under its own headings; its files move with it and the earlier
    draft is removed. The title's text is the words after its fixed start. Each
    index whose text cleaning changed is appended to *changed*. Returns the new
    path, or None on a write failure. Raises
    ValueError when localm kept no headings for it or the number of texts is not
    that of its sections."""
    with _SAVE_REPORT_LOCK:
        old = _saved_report_path(filename)
        before = read_saved_report(filename)
        sections = report_sections(old, before)
        if sections is None or len(sections) != len(texts):
            raise ValueError("the report has no such sections")
        for index, (section, text) in enumerate(zip(sections, texts, strict=True)):
            text = layout.clean(text).replace("\r\n", "\n")
            title = section.heading.startswith(layout.TITLE)
            if title:
                text = " ".join(text.split())
            cleaned = _br._scrub_secrets(scrub(text) if scrub is not None else text)
            if cleaned != text and changed is not None:
                changed.append(index)
            if title:
                section.heading = f"{layout.TITLE} {cleaned or layout.REMOVED_BY_REPORTER}"
            else:
                section.text = cleaned
        files = load_files(old, before)
        path = _br.save_report(render_report(sections), sections=sections)
        if path is None:
            return None
        if files:
            try:
                save_sidecar(path, files)
            except OSError as e:
                from localm.debuglog import logger
                logger.warning("bug report: the files could not be saved: %s", e)
                for gone in (path, _layout_path(path)):
                    try:
                        gone.unlink(missing_ok=True)
                    except OSError as left:
                        logger.warning("bug report: a draft without its files was left: %s", left)
                return None
        for gone in (old, _layout_path(old)):
            try:
                gone.unlink(missing_ok=True)
            except OSError as e:
                from localm.debuglog import logger
                logger.warning("bug report: the earlier draft was left in place: %s", e)
        remove_sidecar(old)
        return path


def report_bytes_digest(data: bytes) -> str:
    """Hex SHA-256 of *data*."""
    return hashlib.sha256(data).hexdigest()


def save_report(text: str, when: Optional[str] = None, kind: str = "bug",
                sections: Optional[list] = None) -> Optional[Path]:
    """Write the report to the data dir and return its path (or None on failure).
    *kind* is ``bug`` or one of ``FEEDBACK_KINDS``, the first word of the file name.
    *when* is a caller-supplied timestamp string (kept injectable for tests)."""
    try:
        from localm.config import home_dir
        base = home_dir() / "bug-reports"
    except Exception:
        # Last-resort fallback (config import failed): stay CONTAINED inside the
        # install, never a shared ~/.localm outside it.
        base = Path(__file__).resolve().parents[2] / "home" / "bug-reports"
    try:
        base.mkdir(parents=True, exist_ok=True)
        if when is None:
            import time
            when = time.strftime("%Y%m%d-%H%M%S")
        path = _write_new(base, when, text, kind)
        if sections is not None:
            try:
                _layout_path(path).write_text(
                    json.dumps(layout.record(sections, text)), encoding="utf-8")
                _layout_path(path).chmod(0o600)
            except OSError as e:
                from localm.debuglog import logger
                logger.warning("bug report: the headings of %s could not be kept (%s), so it "
                               "is sent as one text", path.name, type(e).__name__)
        # The report carries environment diagnostics and a traceback; on a
        # multi-user box it should not be world-readable. chmod is a no-op on
        # Windows, so this is safe cross-platform.
        try:
            path.chmod(0o600)
        except OSError:
            # chmod is a no-op on Windows and only fails on POSIX filesystems
            # that do not support per-file perms (e.g. a FAT or network mount),
            # where the data dir's own perms still apply. The report carries NO
            # secrets (no API key, env, config secrets, or chat content - see
            # the localm.bugreport package docstring).
            pass
        return path
    except Exception:
        return None


_SAVED_REPORT_STAMP_CHARS = frozenset(string.ascii_letters + string.digits + "_-")
_SAVED_REPORT_NAME_MAX = 128


def _is_saved_report_name(name: object) -> TypeGuard[str]:
    """True for ``<kind>-<stamp>.md`` where <kind> is ``bug`` or one of
    ``FEEDBACK_KINDS``, <stamp> is one or more ASCII letters, digits, ``_`` or
    ``-``, and the whole name is at most 128 characters."""
    if not isinstance(name, str) or len(name) > _SAVED_REPORT_NAME_MAX:
        return False
    kind, dash, rest = name.partition("-")
    if kind not in ("bug", *FEEDBACK_KINDS) or not dash or not rest.endswith(".md"):
        return False
    stamp = rest[:-len(".md")]
    return bool(stamp) and all(c in _SAVED_REPORT_STAMP_CHARS for c in stamp)


def read_saved_report(filename: object) -> str:
    """The text of the saved report *filename* in ``<data dir>/bug-reports``.

    *filename* must be a bare ``<kind>-<stamp>.md`` name as ``save_report``
    writes it. Raises ValueError for anything else (a non-string, a path, a
    separator, a different extension) and OSError when the file cannot be read or is not
    valid UTF-8."""
    path = _saved_report_path(filename)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise OSError(f"{filename} is not valid UTF-8") from e


def saved_report_path(filename: object) -> Path:
    """The path of the saved report *filename*; raises ValueError for any other name."""
    return _saved_report_path(filename)


def _saved_report_path(filename: object) -> Path:
    """The path of the saved report *filename* in ``<data dir>/bug-reports``.
    Raises ValueError for anything but a bare ``<kind>-<stamp>.md`` name."""
    if not _is_saved_report_name(filename):
        raise ValueError("not a saved bug-report file name")
    from localm.config import home_dir
    base = (home_dir() / "bug-reports").resolve()
    path = (base / filename).resolve()
    if path.parent != base:
        raise ValueError("not a saved bug-report file name")
    return path


def remove_feedback_draft(filename: object, sha256: object, kind: str) -> Optional[str]:
    """Delete the saved feedback or suggestion draft *filename* of *kind* whose text
    has the digest *sha256*, the draft an edited text replaces. Returns None when
    the file is gone, else the reason it was left in place: not a draft of *kind*,
    its text is not the one with that digest, or it could not be read or deleted."""
    if kind not in FEEDBACK_KINDS or not isinstance(sha256, str):
        return "it is not a feedback draft"
    try:
        path = _saved_report_path(filename)
    except ValueError:
        return "it is not a feedback draft"
    if saved_report_kind(filename) != kind:
        return f"it is not a {kind} draft"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return remove_sidecar(path)
    except (OSError, UnicodeDecodeError) as e:
        return f"it could not be read: {e}"
    if report_digest(text) != sha256.strip().lower():
        return "it changed after it was shown"
    try:
        path.unlink()
    except FileNotFoundError:
        return remove_sidecar(path)
    except OSError as e:
        return f"it could not be deleted: {e}"
    return remove_sidecar(path)


def load_saved_files(filename: object, text: str, *, require_all: bool = False) -> list:
    """The files saved beside the report *filename* whose line is in *text*, as
    ``Attachment`` objects (see ``attachments.load_files``). Raises ValueError for
    a name that is not a saved report's and AttachmentRefused when a file cannot be
    loaded or, with *require_all*, when *text* lists a file that is not saved."""
    return load_files(_saved_report_path(filename), text, require_all=require_all)


def saved_files_folder(filename: object) -> Optional[str]:
    """The folder that holds the files saved beside the report *filename*, or None when
    it has none. Raises ValueError for a name that is not a saved report's."""
    folder = sidecar_dir(_saved_report_path(filename))
    return str(folder) if folder.is_dir() else None


def report_digest(text: str) -> str:
    """Hex SHA-256 of *text* encoded as UTF-8: the identity the GUI echoes back
    to send exactly the report it showed."""
    return report_bytes_digest(text.encode("utf-8"))


# The GUI route offloads save_user_report() to a real worker thread (it does
# blocking file I/O and must not stall the event loop), so two reports filed
# close together can run this function on two DIFFERENT threads at the same
# instant. Two hazards follow: _ring_activity() reads then deletes the shared
# pre_restart.log (a second reader can race the first's unlink), and
# save_report() can open the SAME same-second-timestamped filename for writing
# from two threads at once, interleaving their content into one corrupted file
# instead of cleanly losing one report. This lock serialises both. Scoped to
# this function, not a module-wide lock shared with report_failure's own
# build_report()/save_report() calls: report_failure is the CLI/crash path, a
# separate process per invocation with no in-process concurrency.
_SAVE_REPORT_LOCK = threading.Lock()


def save_user_report(description: str = "", *, summary: str = "",
                     what_i_expected: str = "", what_happened: str = "",
                     include_log: bool = False,
                     client: Optional[dict] = None,
                     extra_hang_trace: str = "",
                     stall_stacks: str = "",
                     scrub: Optional[Callable[[str], str]] = None,
                     log_pid: Optional[int] = None,
                     attachments: Sequence[Attachment] = (),
                     left_out_settings: Optional[Collection[str]] = None) -> Optional[Path]:
    """Build and save a USER-initiated bug report and return its path.

    The shared backend for the GUI "Report a bug" control and the
    ``localm bug-report`` CLI: *description* fills the "What I was doing"
    section, *what_i_expected* and *what_happened* fill their own sections -
    three DISTINCT fields, not one string echoed three times. *summary*
    overrides the title; when omitted it is derived from *what_happened*
    (falling back to *description* when that too is empty), since "what
    happened" makes a more useful issue title than "what I was doing". The safe
    environment snapshot is collected as usual (loaded model, effective backend,
    session mode, a safe config subset, key dependency versions, and the
    in-memory recent-activity log), and with *include_log* the current run's
    on-disk debug log tail is attached (home-scrubbed at source, and with every
    chat-content record dropped by build_digest regardless of what it says -
    never the API key, config secrets, or chat content). *client* is an
    optional GUI-supplied browser context (user agent, page, viewport, recent
    JS console errors). *extra_hang_trace* lets the CLI supply a freeze trace
    it found in a DIFFERENT process (see live_server_hang_trace) - the self-pid
    check below only ever catches the caller's own freeze, which is never the
    CLI's own case. *stall_stacks* (the server's in-memory record of its
    newest stall with every thread's stack and the evidence read at the
    time) is attached in the same section in place of the hang trace file's text. Returns None on a write failure (the
    caller surfaces that rather than reporting a false success). Serialized on
    ``_SAVE_REPORT_LOCK`` (see the comment above that lock) so two GUI-triggered
    calls running on different worker threads at once cannot race the shared
    pre_restart.log read+delete or collide on the same-second report filename.
    *scrub*, when given, is applied to the summary and the three user fields
    before the report is built (so a title cut from them holds no partial
    path) and to the whole report text before it is saved, so the saved file
    holds exactly the scrubbed text. *log_pid*, when given, names the process
    whose own debug log *include_log* attaches (the CLI passes the live
    server's, see live_server_log_pid); else this process's own log.
    *attachments* are the sanitised files the report carries: each is listed by one line
    under ``## Attachments`` and saved in the folder beside the report. Raises
    AttachmentRefused, before anything is written, when they cannot be sent.
    *left_out_settings* is None for the owner's report. Anybody else's names the config
    keys the report leaves out, and holds none of the server's log (see build_sections)."""
    with _SAVE_REPORT_LOCK:
        description = (description or "").strip()
        what_i_expected = (what_i_expected or "").strip()
        what_happened = (what_happened or "").strip()
        if scrub is not None:
            summary, description, what_i_expected, what_happened = (
                scrub(summary or ""), scrub(description), scrub(what_i_expected),
                scrub(what_happened))
        summary = report_title(summary, what_happened, description)
        context: dict = {"operation": "gui-bug-report", "left_out_settings": left_out_settings}
        if description:
            context["what_i_did"] = description
        if what_i_expected:
            context["what_i_expected"] = what_i_expected
        if what_happened:
            context["what_happened"] = what_happened
        if include_log:
            import os
            # The reason matters only when the user ASKED for the log: with
            # include_log false there is nothing to explain, and a "not
            # collected" line would misreport an opt-out as a failure.
            tail, log_unavailable = _recent_log_tail_result(
                pid=log_pid if log_pid is not None else os.getpid())
            if tail:
                context["recent_log_tail"] = tail
            elif log_unavailable:
                context["log_unavailable"] = log_unavailable
            try:
                from localm.config import home_dir
                from localm.update_mechanism.applier import failed_uv_output
                if printed := failed_uv_output(home_dir() / "updates"):
                    context["update_output"] = printed
            except Exception:
                from localm.debuglog import logger
                logger.warning("bug report: what the last update printed could not be read",
                               exc_info=True)
        # Always attach a hang trace captured by THIS run (independent of
        # include_log): it only exists if the server actually froze. Scoped to
        # our own pid like the log tail above, so an old freeze from a previous
        # run is never presented as this report's diagnosis.
        import os as _os
        hang, hang_unavailable = _recent_hang_traces_result(pid=_os.getpid())
        # extra_hang_trace covers the ``localm bug-report`` CLI's own case: it is
        # a separate, short-lived process whose OWN pid never froze, while the
        # server that DID freeze is a different, still-running process - a pid-of-
        # self match finds nothing there, so the CLI looks the live server up itself
        # (live_server_hang_trace) and passes what it found in here instead.
        if extra_hang_trace:
            hang = f"{hang}\n\n{extra_hang_trace}" if hang else extra_hang_trace
        if stall_stacks:
            hang = stall_stacks
        if hang:
            context["hang_traces"] = hang
        elif hang_unavailable:
            context["hang_unavailable"] = hang_unavailable
        # Only a server process writes hang files.
        left_out = hang_files_left_out(pid=_os.getpid()) if _br.armed_instance_id() else ""
        if left_out:
            context["hang_left_out"] = left_out
        if isinstance(client, dict) and client:
            context["client"] = client
        if attachments:
            context["attachments"] = list(attachments)
        sections = build_sections(summary, context=context)
        if scrub is not None:
            for section in sections:
                section.heading, section.text = scrub(section.heading), scrub(section.text)
        text = render_report(sections)
        lines = set(text.splitlines())
        for item in attachments:
            if file_line(item) not in lines:
                raise AttachmentRefused(
                    f"{item.name} could not be listed in the report. Remove it and try again.")
        path = _br.save_report(text, sections=sections)
        if path is not None and attachments:
            try:
                save_sidecar(path, attachments)
            except OSError as e:
                from localm.debuglog import logger
                logger.warning("bug report: the files could not be saved: %s", e)
                try:
                    path.unlink()
                    _layout_path(path).unlink(missing_ok=True)
                except OSError as gone:
                    logger.warning("bug report: the report without its files could not be removed: %s", gone)
                return None
        return path


def saved_report_kind(filename: object) -> str:
    """The kind of the saved report *filename* (``bug`` or one of
    ``FEEDBACK_KINDS``), read from its name. Raises ValueError for anything that
    is not a saved report's bare name."""
    if not _is_saved_report_name(filename):
        raise ValueError("not a saved bug-report file name")
    return filename.partition("-")[0]


def save_feedback(text: str, kind: str, *,
                  scrub: Optional[Callable[[str], str]] = None,
                  edited: bool = False,
                  attachments: Sequence[Attachment] = (),
                  carried: Sequence[Attachment] = ()) -> Optional[Path]:
    """Save feedback or a suggestion (*kind*, one of ``FEEDBACK_KINDS``) as
    ``<kind>-<stamp>.md`` beside the bug reports and return its path (None on a
    write failure). *text* is the person's own text, rendered by
    ``build_feedback``; with *edited*, it is the whole text they edited on
    review, rendered by ``build_feedback_edit``. *scrub*, when given, is applied
    to the text before the report is built and to the whole report before it is
    saved. *attachments* are the sanitised files a new text carries (listed in the
    report, saved beside it, as ``save_user_report`` does). An *edited* text
    carries no new files: its file lines must each match one of *carried*, the
    files of the draft it replaces, and only those files are kept beside the
    saved file. Raises ValueError for any other *kind* and AttachmentRefused, before
    anything is written, when the files cannot be sent, the text is longer than
    ``REPORT_MAX_CHARS`` with them, or an edited text lists a file that is not one
    of *carried*."""
    if kind not in FEEDBACK_KINDS:
        raise ValueError(f"not a feedback kind: {kind!r}")
    if edited and attachments:
        raise AttachmentRefused("An edited text cannot take new files.")
    if scrub is not None:
        text = scrub(text or "")
    report = build_feedback_edit(text) if edited else build_feedback(text, attachments)
    if scrub is not None:
        report = scrub(report)
    files = list(carried) if edited else list(attachments)
    if edited:
        lines = set(report.splitlines())
        kept = [p for p in files if file_line(p) in lines]
        listed = file_lines(report)
        if sorted(listed) != sorted(file_line(p) for p in kept):
            raise AttachmentRefused(
                "The text lists a file that is not attached to this draft. Remove that "
                "line, or attach the file again.")
        files = kept
    if (attachments or files) and len(report) > REPORT_MAX_CHARS:
        raise AttachmentRefused(
            f"The text with its files is {len(report)} characters and the bug-report "
            f"server keeps {REPORT_MAX_CHARS}. Remove a file or shorten the text.")
    if not edited:
        lines = set(report.splitlines())
        for item in files:
            if file_line(item) not in lines:
                raise AttachmentRefused(
                    f"{item.name} could not be listed in the text. Remove it and try again.")
    path = _br.save_report(report, kind=kind)
    if path is not None and files:
        try:
            save_sidecar(path, files)
        except OSError as e:
            from localm.debuglog import logger
            logger.warning("%s: the files could not be saved: %s", kind, e)
            try:
                path.unlink()
            except OSError as gone:
                logger.warning("%s: the text without its files could not be removed: %s", kind, gone)
            return None
    return path
