# SPDX-License-Identifier: AGPL-3.0-or-later
"""Server-management routes: shutdown, restart, bug report, issues, and updater.

The shutdown/restart request helpers and the client-context sanitiser live on
the http_server module and are referenced via ``_hs.``.
"""

from __future__ import annotations

import asyncio
import re
from functools import partial

from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

import localm.inference.http_server as _hs
from localm import scopes
from localm.inference._threadpool_timeout import ThreadCallTimeout, run_in_threadpool_bounded
from localm.inference.errors import format_localm_error
from localm.settings_schema import admin_only_keys


def _watchdog_probe_host(bind_host) -> str:
    """The address the update program asks for the new version: a wildcard bind
    (0.0.0.0 / :: / unset) is not itself connectable, so it is mapped to the
    loopback it covers; a concrete single-interface bind is used AS-IS, since
    that is the only address it answers on.

    Delegates to ``bindhost.self_connect_host``, the single mapping shared with
    ``_hang_alarm._probe_host`` and ``mount_gui_surface``'s self_url, so the
    three cannot disagree about which loopback a ``::`` bind answers on."""
    from localm.bindhost import self_connect_host
    return self_connect_host(bind_host)


# Keep a Changelog's in-progress heading. Case-insensitive with flexible spacing,
# anchored to the line start and the "## " level so it matches only a section heading.
_UNRELEASED_HEADING = re.compile(r"^##[ \t]*\[unreleased\]", re.IGNORECASE)

# The matching link-reference definition at the foot of the file. Anchored to the
# line start and to the ``]:`` definition form, so the same words in prose do not
# match.
_UNRELEASED_LINKDEF = re.compile(r"^\[unreleased\]:[ \t]", re.IGNORECASE)

# Budget for save_user_report(), which does local disk I/O only: read the current
# run's log tail, digest and scrub it, write the report markdown. The value passed
# to run_in_threadpool_bounded is 2x that ceiling, because save_user_report()
# acquires its own _SAVE_REPORT_LOCK inside the call, so this clock also covers
# waiting behind another concurrent save.
_BUG_REPORT_OWN_WORK_TIMEOUT_S = 10.0
_BUG_REPORT_SAVE_TIMEOUT_S = 2 * _BUG_REPORT_OWN_WORK_TIMEOUT_S

# Separate budget for the optional upload. bugreport.upload_report defaults to a 15s
# socket timeout, which urllib applies to the connect and to each read
# independently; this is 2x that pair.
_BUG_REPORT_UPLOAD_TIMEOUT_S = 60.0

#: Seconds within which a second press of Update confirms the processes it ends; then
#: the update the first press prepared is discarded.
_UPDATE_CONFIRM_S = 600.0


def _strip_unreleased(markdown: str) -> str:
    """Return *markdown* with the ``[Unreleased]`` section (and its link-reference
    definition) removed, or UNCHANGED when there is no such section.

    A LINE SCAN, not a regex span across the whole document: it removes exactly
    from the heading up to the next line beginning ``## `` and touches nothing else,
    so it cannot over-match past the section's end into a real release.

    A section that runs to end-of-file (``[Unreleased]`` last or only, the legitimate
    shape of a project with no releases yet) is removed to EOF."""
    lines = markdown.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if _UNRELEASED_HEADING.match(ln)), None)
    if start is None:
        return markdown
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## ")),
               len(lines))
    kept = lines[:start] + lines[end:]
    return "".join(ln for ln in kept if not _UNRELEASED_LINKDEF.match(ln))


def _section_json(section) -> dict:
    """*section* for the window: the title's words are its text."""
    from localm.bugreport import layout
    heading, text = section.heading, section.text
    if heading.startswith(layout.TITLE):
        heading, text = layout.TITLE, layout.title_words(heading)
    return {"heading": heading, "text": text, "place": section.place, "fenced": section.fenced}


async def _saved_report_response(save, show, what: str, *, operator: bool = False) -> dict:
    """Run *save* (blocking; returns the saved path or None) off the event loop and
    return the save routes' response: the file's name, path and text, with the
    digest the send route checks. When the file cannot be read back, its text and
    digest are left out. HTTPException 500 when nothing was saved, 504 when saving
    took too long, both naming *what* was being saved. A report with sections
    carries ``can_send_anyway`` when Network access is off and *operator* is True."""
    from localm import bugreport
    try:
        path = await run_in_threadpool_bounded(save, timeout=_BUG_REPORT_SAVE_TIMEOUT_S)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Saving the {what} timed out: {e}") from e
    if path is None:
        # A failed save must not report success.
        raise HTTPException(500, f"Could not save the {what} to disk.")
    result = {"saved": True, "filename": path.name,
              "path": show(path),
              "maintainer": bugreport.MAINTAINER_EMAIL}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return result
    result["report_markdown"] = text
    result["report_sha256"] = bugreport.report_digest(text)
    sections = bugreport.report_sections(path, text) if path.name.startswith("bug-") else None
    if sections is not None:
        result["sections"] = [_section_json(s) for s in sections]
        from localm import config
        if operator and config.network_mode() == "off":
            result["can_send_anyway"] = True
    return result


def register(app: FastAPI, ctx) -> None:
    require_scope = _hs.require_scope
    _request_shutdown = _hs._request_shutdown
    _request_restart = _hs._request_restart
    _sanitize_client_context = _hs._sanitize_client_context

    @app.post("/v1/server/shutdown",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def server_shutdown_ep():
        """Stop this server cleanly (owner / config-write scope). Loaded models
        are unloaded before the process exits. Returns ``{"stopping": true}``, with
        ``wait_s`` when a private generation is running: the seconds the stop waits
        at most until it ended, and ``exit_wait_s`` when exit steps (coder lessons,
        job and ComfyUI children, cancelled generations) are pending: the seconds
        they can take."""
        from localm.media import held
        wait = await run_in_threadpool(held.private_run_wait)
        from localm import instances
        extra = await run_in_threadpool(instances.extra_wait_s)
        _request_shutdown(instance_id=getattr(app.state, "instance_id", None))
        return {"stopping": True, **({"wait_s": wait} if wait else {}),
                **({"exit_wait_s": extra} if extra else {})}

    @app.post("/v1/server/restart",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def server_restart_ep(request: Request):
        """Restart this server in place (owner / config-write scope). Loaded
        models are unloaded first, then the process restarts with the same command
        line and comes back on the same port. Returns ``{"restarting": true,
        "wait": ...}``, ``wait`` being what is known about this restart."""
        wait = await asyncio.to_thread(_hs._restart_notice, app,
                                       owner=_hs.caller_is_operator(request))
        _request_restart(port=getattr(app.state, "instance_port", None),
                         instance_id=getattr(app.state, "instance_id", None))
        return {"restarting": True, "wait": wait}

    @app.get("/v1/server/saving", dependencies=[Depends(_hs._require_auth)])
    async def server_saving_ep(request: Request):
        """The files localm's app window is writing right now, asked before
        stopping, restarting or updating: ``{"count": n, "failed": k}``, with
        ``files`` (their names) for a caller that may stop the server
        (config:write). ``failed`` counts the writes that failed since the server
        started, so a caller that waits can tell a finished save from a failed
        one. Without an app window both are 0."""
        from localm import appface
        names, failed = appface.saving_files()
        reply: dict = {"count": len(names), "failed": failed}
        if _hs.caller_grants(request, scopes.CONFIG_WRITE):
            reply["files"] = names
        return reply

    @app.post("/v1/server/saving/cancel",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def server_saving_cancel_ep():
        """Cancel every file localm's app window is writing and remove the
        partial files. Returns ``{"count": n}``, the files still being written."""
        from localm import appface
        return {"count": await run_in_threadpool(appface.cancel_saving)}

    @app.get("/v1/server/stall-stacks",
             dependencies=[Depends(require_scope(scopes.ADMIN))])
    async def server_stall_stacks_ep():
        """This server's newest recorded stall with every thread's stack, as
        ``{"stall_stacks": text}`` (``recent_stall_stacks``; empty text when no
        such stall is recorded). For ``localm bug-report`` on the same machine:
        the owner key (or open mode), and 403 unless the server is bound to
        loopback (``app.state.bind_host``; unset counts as not loopback)."""
        if not _hs._is_loopback_host(getattr(app.state, "bind_host", None) or ""):
            raise HTTPException(
                403, "Stall stacks are served only by a server bound to this "
                     "machine (127.0.0.1 or ::1).")
        from localm.inference._stall_watch import recent_stall_stacks
        return {"stall_stacks": recent_stall_stacks()}

    @app.post("/api/bug-report",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def file_bug_report_ep(body: dict, request: Request):
        """Save a bug report from the GUI and return it for review. Never sends.

        Saves an editable markdown report (a safe environment snapshot plus the
        user's note - never keys/config/chat data; with ``include_log`` the
        scrubbed tail of the current run's log) and returns ``filename``,
        ``path``, ``report_markdown`` (the saved text) and ``report_sha256``
        (its digest). Sending is ``POST /api/bug-report/send`` with that
        filename and digest. A body carrying ``upload`` is refused with 400
        before anything is saved. For a caller other than the local operator
        the ``path`` field and the saved report text are path-scrubbed, so
        ``report_markdown`` and what a later send uploads hold no host path, and
        the report holds no owner-only setting and none of the server's log; with
        ``include_log`` the response then says so in ``log_left_out``.
        Requires the owner or config-write scope, and a same-origin request."""
        from localm import bugreport
        if body.get("upload"):
            raise HTTPException(
                400, "A report is sent only after it has been reviewed: save it, "
                     "then send it with POST /api/bug-report/send.")
        # The GUI "Report a bug" button sends ``description``; ``message`` is
        # accepted as an alias so the documented payload and CLI-shaped callers both
        # work.
        description = (body.get("description") or body.get("message") or "").strip()
        # What the user expected and what actually happened are distinct optional
        # fields, not duplicates of description. A client sending only ``description``
        # still works.
        what_i_expected = (body.get("what_i_expected") or "").strip()
        what_happened = (body.get("what_happened") or "").strip()
        if not description and not what_happened:
            raise HTTPException(400, "Please describe the problem before sending.")
        # Optional browser context the GUI attaches (user agent, page, viewport,
        # recent JS console errors). Untrusted client input: only known fields are
        # taken, coerced to strings and size-capped. Rendered as plain text in a
        # markdown code fence, never executed.
        client = _sanitize_client_context(body.get("client"))
        show = _hs.path_formatter(request)
        ids, attached = _take_staged(body, request)
        # Off the event loop and bounded: a synchronous log read, scrub and file write
        # on the loop stalls every concurrent request. See _BUG_REPORT_SAVE_TIMEOUT_S.
        def _save():
            from localm.inference._stall_watch import recent_stall_stacks
            return bugreport.save_user_report(
                description, what_i_expected=what_i_expected, what_happened=what_happened,
                include_log=bool(body.get("include_log")), client=client,
                stall_stacks=recent_stall_stacks(),
                scrub=None if show is str else show, attachments=attached,
                left_out_settings=None if _hs.caller_is_operator(request) else admin_only_keys())

        try:
            result = await _saved_report_response(_save, show, "bug report",
                                                  operator=_hs.caller_is_operator(request))
        except bugreport.AttachmentRefused as e:
            raise HTTPException(400, e.reason) from e
        folder = bugreport.saved_files_folder(result["filename"]) if result.get("filename") else None
        if folder:
            result["files_folder"] = show(folder)
        bugreport.STAGED.release(ids)
        if body.get("include_log") and not _hs.caller_is_operator(request):
            from localm.bugreport.assembly import LOG_NOT_INCLUDED
            result["log_left_out"] = LOG_NOT_INCLUDED
        return result

    @app.get("/api/bug-report/attachments/capability",
             dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def bug_attachment_capability_ep():
        """What a report can carry: ``{text, images, reason, max_files, max_text_bytes,
        max_image_bytes}``. ``images`` and ``text`` are False while the bug-report server
        cannot store that kind of file; ``reason`` says why (the picture reason when both
        are False)."""
        from localm.bugreport import attachments as _a
        pictures, pictures_reason = await asyncio.to_thread(_a.file_capability, "image")
        texts, texts_reason = await asyncio.to_thread(_a.file_capability, "text")
        reason = "" if pictures and texts else (pictures_reason if not pictures else texts_reason)
        return {"text": texts, "images": pictures, "reason": reason,
                "max_files": _a.MAX_FILES, "max_text_bytes": _a.MAX_TEXT_BYTES,
                "max_image_bytes": _a.MAX_IMAGE_BYTES}

    @app.post("/api/bug-report/attachments",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def stage_bug_attachment_ep(body: dict, request: Request):
        """Sanitise one file for a bug report and keep it in memory until the report
        is saved. *body* is ``{"name", "data_b64", "group"}``: *group* (optional, 0 to 16
        lowercase letters) names the card the file is for; the limits of one report
        (5 files, one name once) count the files of a group only.
        Returns ``{id, name, kind, mime,
        bytes, sha256, redactions, note, sendable, reason, preview}``: *preview* is the
        text the report will carry, or a ``data:`` URL of the cleaned picture, and
        *sendable* False (with *reason*) when the file cannot go with a report yet.
        Nothing is written to disk. 400 with the reason for a file that cannot be
        attached. For a caller other than the local operator the text is
        path-scrubbed before it is hashed. Requires the owner or config-write scope,
        and a same-origin request."""
        import base64
        import binascii
        from localm import bugreport
        from localm.bugreport import attachments as _a
        name, encoded = body.get("name"), body.get("data_b64")
        if not isinstance(name, str) or not isinstance(encoded, str) or not encoded:
            raise HTTPException(400, "Send the file as {name, data_b64}.")
        if len(encoded) > (max(_a.MAX_IMAGE_BYTES, _a.MAX_TEXT_BYTES) * 4) // 3 + 8:
            raise HTTPException(400, "That file is too large to attach.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as e:
            raise HTTPException(400, "The file data is not valid base64.") from e
        show = _hs.path_formatter(request)
        group = body.get("group", "")
        if not isinstance(group, str) or not re.fullmatch(r"[a-z]{0,16}", group):
            raise HTTPException(400, "group must be the name of the card the file is for.")
        owner = _hs.principal_id(request)

        def mine(file_owner):
            return _hs.job_owner_ok(request, file_owner)
        replaces = body.get("replaces")
        if replaces is not None and not isinstance(replaces, str):
            raise HTTPException(400, "replaces must be the id of the staged file it replaces.")

        def _stage():
            item = bugreport.sanitize(name, data, scrub=None if show is str else show)
            key, item = bugreport.STAGED.stage(item, group, replaces, owner, mine)
            return key, item, _a.unsendable_reason(item)

        try:
            key, item, reason = await run_in_threadpool_bounded(
                _stage, timeout=_BUG_REPORT_SAVE_TIMEOUT_S)
        except bugreport.AttachmentRefused as e:
            raise HTTPException(400, e.reason) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Cleaning the file timed out: {e}") from e
        return _staged_json(key, item, reason)

    def _staged_json(key: str, item, reason, checked: bool = True):
        import base64
        preview = (item.data.decode("utf-8") if item.kind == "text" else
                   f"data:{item.mime};base64," + base64.b64encode(item.data).decode("ascii"))
        return {"id": key, "name": item.name, "kind": item.kind, "mime": item.mime,
                "bytes": len(item.data), "sha256": item.sha256, "redactions": item.redactions,
                "note": item.note, "sendable": reason is None, "reason": reason or "",
                "checked": checked, "preview": preview}

    @app.get("/api/bug-report/attachments",
             dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def list_bug_attachments_ep(request: Request, group: str = ""):
        """The files this caller staged for the card *group* (0 to 16 lowercase letters;
        an owner or admin key sees every caller's), oldest first, as ``{"files": [...]}`` in
        the shape the staging route returns each file in, so a page that was reloaded can
        show them again and clear or send them. A file is listed with ``checked: false``
        and as sendable, because the bug-report server is not asked here: it is asked when a
        file is attached and when the report is saved. Nothing is written. 400 for a malformed group."""
        from localm import bugreport
        from localm.bugreport import attachments as _a
        if not re.fullmatch(r"[a-z]{0,16}", group):
            raise HTTPException(400, "group must be the name of the card the files are for.")
        held = bugreport.STAGED.items(
            group, lambda file_owner: _hs.job_owner_ok(request, file_owner))
        return {"files": [
            _staged_json(k, a, _a.unsendable_reason(a, ask_server=False), checked=False)
            for k, a in held]}

    @app.delete("/api/bug-report/attachments/{attachment_id}",
                dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def drop_bug_attachment_ep(attachment_id: str, request: Request):
        """Forget a file staged for a bug report by this caller (an owner or admin key may
        forget any). Always ``{"dropped": true}``."""
        from localm import bugreport
        bugreport.STAGED.drop(
            attachment_id, lambda file_owner: _hs.job_owner_ok(request, file_owner))
        return {"dropped": True}

    def _take_staged(body: dict, request: Request):
        """The staged files named by ``attachment_ids`` in *body* as (ids, files); 400 for
        a malformed list or an id that is not staged or not this caller's."""
        from localm import bugreport
        from localm.bugreport.attachments import MAX_FILES
        ids = body.get("attachment_ids") or []
        if (not isinstance(ids, list) or len(ids) > MAX_FILES
                or not all(isinstance(i, str) for i in ids)):
            raise HTTPException(400, "attachment_ids must be a list of the ids staged for this report.")
        try:
            return ids, bugreport.STAGED.take(
                ids, lambda file_owner: _hs.job_owner_ok(request, file_owner))
        except bugreport.AttachmentRefused as e:
            raise HTTPException(400, e.reason) from e

    @app.post("/api/feedback",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def save_feedback_ep(body: dict, request: Request):
        """Save feedback or a suggestion from the GUI and return it for review.
        Never sends.

        *body* is ``{"kind": "feedback" | "suggestion", "text": ...}``. Saves an
        editable markdown file with that text and the localm version, nothing
        else, and returns ``filename``, ``path``, ``maintainer``,
        ``report_markdown`` and ``report_sha256`` as ``POST /api/bug-report``
        does; sending is ``POST /api/bug-report/send`` with that filename and
        digest. With ``"edited": true``, *text* is the whole text the person
        edited on review, saved as it is (without its closing edit note, which is
        added back), and the response also carries ``text_changed``: True when
        the saved text is not the text sent in (a secret or a path was scrubbed
        from it), so it must be reviewed again before it is sent. An edited text
        may name the draft it replaces, ``"replaces": {"filename", "sha256"}``
        (the saved file of the same kind and the digest it was shown with): once
        the edit is saved that draft is deleted, and the response carries
        ``replaced`` (True when it is gone) and, when it was left in place,
        ``replace_error`` with the reason. For a caller
        other than the local operator the text is path-scrubbed before it is
        saved. 400 for another kind or an empty text, 500 when the file cannot be
        written, 504 when saving takes too long. ``attachment_ids`` (the ids
        ``POST /api/bug-report/attachments`` returned, at most 5) puts those files
        into a new text as ``POST /api/bug-report`` does: every file is kept in a
        folder beside the saved text, named in the response as ``files_folder``;
        an edited text takes none (400) and keeps the files of the draft it
        replaces whose line it still lists, and a line that lists a file the draft
        does not hold is a 400. Requires the owner
        or config-write scope, and a same-origin request."""
        from localm import bugreport
        kind, text = body.get("kind"), body.get("text")
        edited = body.get("edited") is True
        if not isinstance(kind, str) or kind not in bugreport.FEEDBACK_KINDS:
            raise HTTPException(400, 'kind must be "feedback" or "suggestion".')
        if not isinstance(text, str) or not (bugreport.edited_feedback_text(text) if edited
                                             else bugreport.feedback_text(text)):
            raise HTTPException(400, "Please write something before sending.")
        replaces = body.get("replaces") if edited else None
        if replaces is not None and not isinstance(replaces, dict):
            raise HTTPException(400, 'replaces must be {"filename", "sha256"}.')
        show = _hs.path_formatter(request)
        removal: dict = {}
        ids, attached = _take_staged(body, request)
        if edited and ids:
            raise HTTPException(400, "An edited text cannot take new files.")
        carried: list = []
        if edited and replaces is not None:
            try:
                if bugreport.saved_report_kind(replaces.get("filename")) == kind:
                    carried = bugreport.load_saved_files(replaces.get("filename"), text)
            except bugreport.AttachmentRefused as e:
                raise HTTPException(400, e.reason) from e
            except ValueError:
                carried = []

        def _save():
            path = bugreport.save_feedback(text, kind, scrub=None if show is str else show,
                                           edited=edited, attachments=attached, carried=carried)
            if path is not None and replaces is not None:
                removal["error"] = bugreport.remove_feedback_draft(
                    replaces.get("filename"), replaces.get("sha256"), kind)
            return path

        try:
            result = await _saved_report_response(_save, show, kind)
        except bugreport.AttachmentRefused as e:
            raise HTTPException(400, e.reason) from e
        folder = bugreport.saved_files_folder(result["filename"]) if result.get("filename") else None
        if folder:
            result["files_folder"] = show(folder)
        bugreport.STAGED.release(ids)
        if edited:
            saved = result.get("report_markdown")
            result["text_changed"] = (
                saved is None
                or bugreport.without_edit_note(saved) != bugreport.without_edit_note(text))
        if "error" in removal:
            result["replaced"] = removal["error"] is None
            if removal["error"] is not None:
                result["replace_error"] = removal["error"]
                from localm.debuglog import logger
                logger.warning("feedback: the earlier %s draft was left in place: %s", kind,
                               removal["error"])
        return result

    @app.post("/api/bug-report/edit",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def edit_bug_report_ep(body: dict, request: Request):
        """Save a bug report again with the section texts edited on review.

        *body* is ``{"filename", "sha256", "texts"}``: the draft, the digest it
        was shown with and one text per section, in order. The headings are the
        ones localm kept for the draft. Returns what ``POST /api/bug-report``
        returns, and ``text_changed``: True when cleaning removed something from a
        text, so it must be reviewed again. 400 for anything else, 409 when the
        draft changed after it was shown."""
        from localm import bugreport
        filename, digest, texts = body.get("filename"), body.get("sha256"), body.get("texts")
        if not (isinstance(filename, str) and isinstance(digest, str) and isinstance(texts, list)
                and all(isinstance(t, str) for t in texts)):
            raise HTTPException(400, "Expected filename, sha256 and texts.")
        try:
            current = bugreport.read_saved_report(filename)
        except ValueError as e:
            raise HTTPException(400, "Not a saved bug report file name.") from e
        except OSError as e:
            raise HTTPException(404, "That saved bug report could not be read.") from e
        if bugreport.report_digest(current) != digest.strip().lower():
            raise HTTPException(
                409, "The saved report changed after it was shown. Review it again "
                     "before sending.")
        show = _hs.path_formatter(request)

        changed: list = []

        def _save():
            return bugreport.save_edited_report(filename, texts,
                                                scrub=None if show is str else show,
                                                changed=changed)

        try:
            result = await _saved_report_response(_save, show, "bug report",
                                                  operator=_hs.caller_is_operator(request))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        result["text_changed"] = bool(changed)
        return result

    @app.post("/api/bug-report/send",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def send_bug_report_ep(body: dict, request: Request):
        """Upload a report the user has reviewed, as a GitHub issue via the
        configured proxy.

        *body* names a report saved by ``POST /api/bug-report`` or ``POST
        /api/feedback``, whose kind is sent with it: ``filename``
        and ``sha256``, the ``report_sha256`` that route returned. The saved
        file is uploaded only when its current text has that digest, so what is
        sent is the text the user was shown, without its closing edit note;
        the issue title is the report's own first heading.
        ``send_anyway: true`` sends this one report while Network access is
        off, with the setting left as it is; only the owner (open mode, or an
        owner key or session) may send it, any other caller gets 403 before
        anything is read or sent. A refusal because Network access is off
        (``upload_stage`` ``network_off``) carries ``can_send_anyway``, True
        for the owner.
        400 for a missing or invalid filename or digest, 404 when the file
        cannot be read, 409 when its text no longer matches the digest. A
        failed upload returns 200 with ``uploaded`` False and a diagnosed
        ``upload_stage``/``upload_message``, never success, and the file stays
        saved."""
        from localm import bugreport
        is_owner = _hs.caller_is_operator(request)
        send_anyway = body.get("send_anyway") is True
        if send_anyway and not is_owner:
            raise HTTPException(
                403, "Only the owner can choose Send anyway for a bug report.")
        filename = body.get("filename")
        digest = body.get("sha256")
        if not isinstance(digest, str) or not digest:
            raise HTTPException(400, "Missing the reviewed report's sha256.")
        try:
            text = bugreport.read_saved_report(filename)
        except ValueError as e:
            raise HTTPException(400, "Not a saved bug report file name.") from e
        except OSError as e:
            raise HTTPException(404, "That saved bug report could not be read.") from e
        if bugreport.report_digest(text) != digest.strip().lower():
            raise HTTPException(
                409, "The saved report changed after it was shown. Review it again "
                     "before sending.")
        title = bugreport.report_title_from_markdown(text)
        kind = bugreport.saved_report_kind(filename)
        result: dict = {"filename": filename, "maintainer": bugreport.MAINTAINER_EMAIL}
        try:
            pictures = await asyncio.to_thread(
                partial(bugreport.load_saved_files, filename, text, require_all=True))
        except bugreport.AttachmentRefused as e:
            raise HTTPException(409, e.reason) from e
        # With pictures the send has its own deadline (send_budget_s), and the offload
        # waits five seconds longer so that deadline, not this clock, ends the send.
        saved = bugreport.saved_report_path(filename)
        _, parts = await asyncio.to_thread(bugreport.split_for_upload, saved, text)
        upload_budget = (bugreport.send_budget_s(pictures + parts) + 10.0 if pictures or parts
                         else _BUG_REPORT_UPLOAD_TIMEOUT_S)

        # Off the event loop: a blocking HTTPS POST to the upload proxy on
        # upload_report's own 15s socket timeout.
        def _upload():
            return bugreport.upload_saved_report(title, saved, text, pictures,
                                                 send_anyway=send_anyway, kind=kind)

        try:
            up = await run_in_threadpool_bounded(_upload, timeout=upload_budget)
            result["uploaded"] = True
            if isinstance(up, dict) and up.get("url"):
                result["issue_url"] = up["url"]
            if isinstance(up, dict) and up.get("inline"):
                result["inline"] = True
        except bugreport.RateLimitedError as e:
            # Rate limited: hand the GUI a structured signal so it can count down
            # and auto-retry. The file is still saved.
            result["uploaded"] = False
            result["rate_limited"] = True
            result["retry_after"] = e.retry_after
            result["upload_stage"] = e.stage or "rate_limited"
            result["upload_message"] = e.hint or f"rate limited; retry in {e.retry_after}s"
            result["upload_error"] = f"rate limited; retry in {e.retry_after}s"
        except bugreport.LocalmError as e:
            result["uploaded"] = False
            result["upload_stage"] = e.stage or "unknown"
            result["upload_message"] = e.hint or e.summary
            result["upload_error"] = format_localm_error(e)
            if e.stage == "network_off":
                result["can_send_anyway"] = is_owner
        except ThreadCallTimeout:
            # The offload's own budget, not upload_report's. Reported in the same
            # shape as every other upload failure rather than raised: the report is
            # on disk and the GUI still offers the download and the retry.
            result["uploaded"] = False
            result["upload_stage"] = "upload"
            result["upload_message"] = (
                "The upload did not complete in time. The report is saved - "
                "you can retry, or download it and send it by hand."
                if kind == "bug" else "The upload did not complete in time.")
            # Not str(e): ThreadCallTimeout's message names the offloaded callable
            # by __qualname__, which the client has no use for. The budget and the
            # callable are already logged at WARNING by run_in_threadpool_bounded.
            result["upload_error"] = (
                f"the upload did not finish within {upload_budget:.0f}s")
        return result

    @app.get("/api/issues", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def issues_ep():
        """The reports this install filed, each looked up by number through
        the proxy. Rows are ``{number, title, state, closed_at, html_url}``; a row
        whose lookup failed, or that the lookup's time budget did not reach,
        carries ``error`` instead of ``state``. ``persisted`` is False when the
        record is kept in memory only (privacy mode)."""
        from localm import issue_tracker
        if not issue_tracker.available():
            return {"available": False, "issues": []}
        issues = await asyncio.to_thread(issue_tracker.filed_status)
        return {"available": True, "issues": issues,
                "persisted": issue_tracker.persists(),
                "issues_url": issue_tracker.ISSUES_URL}

    @app.get("/api/update/check", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def update_check_ep():
        """Check the proxy for a newer release. Read-only; never applies. Returns
        ``{available, current, latest, newer, comparable, notes, published_at, asset,
        signature}`` or ``{available:false}`` / ``{available:true, error}``."""
        from localm import updater
        from localm.bugreport import LocalmError
        if not updater.available():
            return {"available": False}
        try:
            info = await asyncio.to_thread(updater.check)
            info["available"] = True
            return info
        except LocalmError as e:
            return {"available": True, "error": format_localm_error(e)}

    @app.get("/api/changelog", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def changelog_ep():
        """The released changelog of this build, newest first. Read-only.
        Returns ``{available, version, markdown}``, or ``{available: false}`` when
        the changelog file is absent from this build. The in-progress
        ``[Unreleased]`` section is removed from ``markdown``; sections of
        published prereleases are kept. Requires the config-read scope."""
        import localm
        from localm import updater
        try:
            markdown = (updater.repo_root() / "CHANGELOG.md").read_text(encoding="utf-8")
        except OSError:
            return {"available": False}
        return {"available": True, "version": localm.__version__,
                "markdown": _strip_unreleased(markdown)}

    @app.get("/api/update/releases", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def update_releases_ep():
        """The releases a user can choose to install. Read-only. Returns ``{available, current, releases}``, ``{available:false}``
        when the updater is not configured, or ``{available:true, error}``."""
        from localm import updater
        from localm.bugreport import LocalmError
        if not updater.available():
            return {"available": False}
        try:
            info = await asyncio.to_thread(updater.list_versions)
        except LocalmError as e:
            return {"available": True, "error": format_localm_error(e)}
        info["available"] = True
        return info

    def _probes_held(fn, *args, **kwargs):
        """Call *fn* with the GPU meter's torch probe children and runtime probe
        daemon held (``discover.torch_probes_held``, ``_loader.probe_daemon_held``):
        while an update or rollback replaces the install's files, a probe child
        would run from a half-replaced tree and hold PyTorch's libraries or the
        native runtime. Blocks: call it off the event loop."""
        from localm import discover
        from localm.inference.backends.llamacpp._loader import probe_daemon_held
        with discover.torch_probes_held(), probe_daemon_held():
            return fn(*args, **kwargs)

    #: Held while an update is prepared through the program its build ships.
    _handing = asyncio.Lock()

    def _discard(prepared) -> None:
        """Delete what *prepared* holds; a failure is logged."""
        try:
            prepared.discard()
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.warning("the prepared update to %s could not be deleted: %s",
                         prepared.new, e)

    def _expire(armed) -> None:
        """Disarm the owner's first press *armed* (``app.state.update_confirm``) once
        :data:`_UPDATE_CONFIRM_S` has passed and no press took it, and discard what it
        prepared, in a thread."""
        if getattr(app.state, "update_confirm", None) is armed:
            app.state.update_confirm = None
            asyncio.get_running_loop().run_in_executor(None, _discard, armed[3])

    async def _with_applier(request: Request, asset_id, **kwargs):
        """:func:`_hand_over` for one press at a time: 409 while another press is
        preparing an update or one was handed over, with the reply's notes, files and
        error shown to this caller as :func:`path_formatter` does."""
        if (_handing.locked() or getattr(app.state, "update_handed_off", False)
                or _hs.card_restart.is_set()):
            raise HTTPException(409, "An update of localm is already being started.")
        async with _handing:
            res = await _hand_over(request, asset_id, **kwargs)
        if res is not None:
            show = _hs.path_formatter(request)
            for key in ("notes", "edited"):
                res[key] = [show(v) for v in res.get(key) or ()]
            if res.get("error"):
                res["error"] = show(res["error"])
        return res

    async def _hand_over(request: Request, asset_id, **kwargs):
        """Install the build *asset_id* through the program it ships
        (``localm.updater_handoff``): prepare and check it, then restart into it. When
        other processes of localm run, an owner's first press answers ``{applied: false,
        needs_confirmation: "processes", processes, error}`` naming them and keeps the
        prepared update; the owner's second press for the same build within
        :data:`_UPDATE_CONFIRM_S` that finds the same processes is the agreement to end
        them, and uses what was prepared; once that window has passed, what the first press
        prepared is discarded (:func:`_expire`). Anyone else gets 403, and the owner's first press
        stays armed: only an owner's press uses or discards it. Raises LocalmError or
        ``updater.UnverifiedBuild``."""
        import time as _time

        from localm import updater_handoff
        target = (asset_id, kwargs.get("target_version"))
        owner = _hs.caller_is_operator(request)
        asked = getattr(app.state, "update_confirm", None) if owner else None
        if owner:
            app.state.update_confirm = None
        prepared = None
        if asked and asked[1] == target and _time.monotonic() - asked[2] < _UPDATE_CONFIRM_S:
            prepared = await asyncio.to_thread(updater_handoff.look_around, asked[3])
        elif asked:
            asked[3].discard()
        if prepared is None:
            prepared = await asyncio.to_thread(_probes_held, updater_handoff.prepare,
                                               asset_id, **kwargs)
        keys = sorted(p["key"] for p in prepared.processes)
        if keys:
            if not owner:
                prepared.discard()
                raise HTTPException(403, "Ending the other processes of localm for an update "
                                         "requires an owner (admin) key.")
            if not (asked and asked[3] is prepared and asked[0] == keys):
                armed = (keys, target, _time.monotonic(), prepared)
                app.state.update_confirm = armed
                asyncio.get_running_loop().call_later(_UPDATE_CONFIRM_S, _expire, armed)
                return {"applied": False, "needs_confirmation": "processes",
                        "processes": prepared.processes,
                        "error": f"The update to {prepared.new} restarts or ends these "
                                 "processes of localm: "
                                 f"{updater_handoff.describe(prepared.processes)}. A server "
                                 "restarts into the new version by itself, and its helpers end with "
                                 "it and start again (crash watchdog, KoboldCpp, ComfyUI); a chat "
                                 "or a command ends; an MCP server is started again by its "
                                 "client. The same request again restarts or ends them and "
                                 "updates."}
        port = getattr(app.state, "instance_port", None)
        prepared.watch = {"host": _watchdog_probe_host(getattr(app.state, "bind_host", None)),
                          "port": port,
                          "scheme": getattr(app.state, "instance_scheme", None) or "http"}
        app.state.update_handed_off = True
        kept = getattr(app.state, "update_confirm", None)
        if kept is not None and kept[3] is not prepared:
            app.state.update_confirm = None
            kept[3].discard()
        wait = await asyncio.to_thread(_hs._restart_notice, app,
                                       owner=_hs.caller_is_operator(request), update=True)
        _request_restart(port=port, instance_id=getattr(app.state, "instance_id", None),
                         update=prepared)
        return {"applied": True, "version": prepared.new, "restarting": True, "wait": wait,
                "handed_off": True, "verified": prepared.verified,
                "verify_reason": prepared.verify_reason, "downgrade": prepared.downgrade,
                "edited": prepared.edited, "notes": prepared.notes, "available": True}

    async def _apply_selected(request: Request, body: dict):
        """Install the release ``body["version"]``, OWNER only. Its asset and
        signature come from the proxy, never from the client. A build whose
        signature does not verify answers ``{applied: false, needs_confirmation:
        "unverified", version, reason, sha256}`` without installing anything; the
        client installs it by repeating the request with ``allow_unverified: true``
        and that ``sha256``. Only an owner reaches the install, so its reply is
        never path-scrubbed."""
        from localm import updater
        from localm.bugreport import LocalmError
        if not _hs.caller_is_operator(request):
            raise HTTPException(
                403, "Installing a chosen version requires an owner (admin) key: it can "
                "replace the running code with an earlier version.")
        version = body.get("version")
        allow_unverified = body.get("allow_unverified") is True
        sha256 = body.get("sha256")
        if not isinstance(version, str) or not version.strip() or len(version) > 64:
            raise HTTPException(400, "version must be a release version string.")
        if sha256 is not None and not (
                isinstance(sha256, str) and len(sha256) == 64
                and all(c in "0123456789abcdefABCDEF" for c in sha256)):
            raise HTTPException(400, "sha256 must be a 64-character hex string.")
        if allow_unverified and sha256 is None:
            raise HTTPException(400, "allow_unverified needs the sha256 of the build "
                                     "you confirmed.")
        try:
            rel = await asyncio.to_thread(updater.fetch_release, version.strip())
        except LocalmError as e:
            raise HTTPException(502, format_localm_error(e)) from e
        asset = rel.get("asset") or {}
        if not asset.get("id"):
            raise HTTPException(400, "This release has no downloadable build attached.")
        try:
            return await _with_applier(request, asset["id"], signature=rel.get("signature"),
                                       target_version=rel["version"],
                                       allow_unverified=allow_unverified,
                                       expect_sha256=sha256)
        except updater.UnverifiedBuild as e:
            return {"applied": False, "needs_confirmation": "unverified",
                    "version": rel["version"], "reason": e.reason, "sha256": e.sha256}
        except LocalmError as e:
            return {"applied": False, "error": format_localm_error(e)}

    @app.post("/api/update/apply", dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def update_apply_ep(request: Request):
        """Install the latest update: download, verify and check it, then hand it over
        to its update program and restart into it. Only an explicit request applies an
        update; localm never updates itself. An update that was not started is reported
        as an error, never as success. The build to install is chosen by the server from
        the latest release, not taken from the request. The ``error``, ``notes`` and
        ``edited`` fields are path-scrubbed for a caller other than the local operator.

        A JSON body ``{"version": V}`` installs release V instead, older ones
        included. That form needs an owner (admin) key (403 otherwise) and answers
        400 for an invalid ``version`` or ``sha256``. A build whose signature does
        not verify answers ``{applied: false, needs_confirmation: "unverified",
        version, reason, sha256}`` without installing anything; repeating the
        request with ``allow_unverified: true`` and that ``sha256`` installs it.
        The reply of that form is never path-scrubbed."""
        import json as _json

        from localm import updater
        from localm.bugreport import LocalmError
        if not updater.available():
            raise HTTPException(400, "The updater is not configured.")
        raw = await request.body()
        if raw.strip():
            try:
                body = _json.loads(raw)
            except (ValueError, RecursionError):
                raise HTTPException(400, "The request body is not valid JSON.") from None
            if not isinstance(body, dict):
                raise HTTPException(400, "The request body must be a JSON object.")
            if "version" in body:
                return await _apply_selected(request, body)
        try:
            info = await asyncio.to_thread(updater.check)
        except LocalmError as e:
            raise HTTPException(502, format_localm_error(e)) from e
        if not info.get("newer"):
            if info.get("comparable", True) is False:
                return {"applied": False,
                        "reason": "could not tell whether the latest release is newer "
                                  "(unrecognized version format)",
                        "current": info.get("current"), "latest": info.get("latest")}
            return {"applied": False, "reason": "already up to date",
                    "current": info.get("current")}
        asset = info.get("asset") or {}
        if not asset.get("id"):
            raise HTTPException(400, "This release has no downloadable build attached.")
        try:
            return await _with_applier(request, asset["id"], signature=info.get("signature"))
        except LocalmError as e:
            return {"applied": False,
                    "error": _hs.path_formatter(request)(format_localm_error(e))}

    # -----------------------------------------------------------------------
    #  Installed parts: which version each part is at, and the repair
    # -----------------------------------------------------------------------

    @app.get("/api/update/parts", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def update_parts_ep(request: Request, files: bool = False):
        """Which version each part of the install is at against the installed
        localm version: ``{app,
        install_record, install_record_matches, deps_problems, runtime,
        components, problems, consistent, last_steps}``. Read-only. With *files* it also
        looks for packages with lost files, once until a repair: that takes seconds.
        Without it the answer has what an earlier look found.
        For a caller other than the local operator ``problems`` and each ``last_steps``
        note are path-scrubbed, and the ``target`` of ``runtime`` is None."""
        from localm import updater_parts
        parts = await asyncio.to_thread(updater_parts.installed_parts, files="kept" if files else "known")
        fmt = _hs.path_formatter(request)
        parts["problems"] = [fmt(p) for p in parts["problems"]]
        for step in parts["last_steps"]:
            step["note"] = fmt(step["note"])
        if not _hs.caller_is_operator(request):
            parts["runtime"] = {**(parts.get("runtime") or {}), "target": None}
        return parts

    @app.post("/api/update/repair", dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def update_repair_ep(request: Request):
        """Bring every part of the install to the installed localm version:
        the dependencies now, the native runtime and
        the components during the restart that follows. OWNER-only. Returns
        ``{repaired, notes, restarting}``, or ``{repaired: false, error}`` when a
        step failed (the dependencies are put back as they were)."""
        from localm import updater_parts
        from localm.bugreport import LocalmError
        if not _hs.caller_is_operator(request):
            raise HTTPException(
                403, "Repairing the install requires an owner (admin) key: it reinstalls "
                "localm's packages and native runtime.")
        try:
            res = await asyncio.to_thread(_probes_held, updater_parts.repair, defer=True)
        except LocalmError as e:
            return {"repaired": False, "error": format_localm_error(e)}
        out = {"repaired": True, "notes": res["notes"], "restarting": False}
        if res["restart_needed"]:
            out["wait"] = await asyncio.to_thread(_hs._restart_notice, app, owner=True)
            _request_restart(port=getattr(app.state, "instance_port", None),
                             instance_id=getattr(app.state, "instance_id", None))
            out["restarting"] = True
        return out

    # -----------------------------------------------------------------------
    #  Integrity: localm's files against the installed release
    # -----------------------------------------------------------------------

    def _integrity_paths(body):
        paths = body.get("paths") if isinstance(body, dict) else None
        if paths is None:
            return None
        if not (isinstance(paths, list) and len(paths) <= 10000
                and all(isinstance(p, str) and 0 < len(p) <= 1024 for p in paths)):
            raise HTTPException(400, "paths must be a list of file paths.")
        return paths

    async def _integrity_body(request: Request) -> dict:
        import json as _json
        raw = await request.body()
        if not raw.strip():
            return {}
        try:
            body = _json.loads(raw)
        except (ValueError, RecursionError):
            raise HTTPException(400, "The request body is not valid JSON.") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "The request body must be a JSON object.")
        return body

    def _integrity_owner(request: Request, what: str) -> None:
        if not _hs.caller_is_operator(request):
            raise HTTPException(403, f"{what} requires an owner (admin) key: it changes "
                                "which of localm's files count as the release's.")

    @app.get("/api/integrity", dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def integrity_ep(request: Request):
        """The integrity check's settings and the last result in this server:
        ``{at_start, notice, pending, running, result}`` (``integrity.state``).
        Read-only; ``result`` is None until a check ran."""
        from localm import integrity
        out = await asyncio.to_thread(integrity.state)
        if out["result"] is not None and out["result"].get("reason"):
            out["result"] = {**out["result"],
                             "reason": _hs.path_formatter(request)(out["result"]["reason"])}
        return out

    @app.post("/api/integrity/check",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def integrity_check_ep(request: Request):
        """Run the integrity check now; the JSON body ``{full}`` reads every file in
        full. Returns the result (``integrity.check``)."""
        from localm import integrity
        body = await _integrity_body(request)
        res = await asyncio.to_thread(integrity.run, full=body.get("full") is True)
        if res.get("reason"):
            res = {**res, "reason": _hs.path_formatter(request)(res["reason"])}
        return res

    @app.post("/api/integrity/keep",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def integrity_keep_ep(request: Request):
        """Keep the differing files ``{paths}`` (default every differing one) as the
        user's own. OWNER-only. Returns ``{kept, result}``."""
        from localm import integrity
        _integrity_owner(request, "Keeping changed files")
        paths = _integrity_paths(await _integrity_body(request))
        if paths is None:
            found = await asyncio.to_thread(integrity.check)
            paths = found["differ"] + found["missing"]
        why = await asyncio.to_thread(integrity.refusal, paths)
        if why:
            raise HTTPException(400, _hs.path_formatter(request)(why))
        try:
            done = await asyncio.to_thread(integrity.keep, paths)
        except (integrity.IntegrityError, OSError) as e:
            from localm.debuglog import logger
            logger.warning("integrity: keeping %d file(s) failed: %s", len(paths), e)
            raise HTTPException(500, "Your changes could not be recorded; the log says "
                                "why.") from None
        return {"kept": done, "result": await asyncio.to_thread(integrity.run)}

    @app.post("/api/integrity/repair",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def integrity_repair_ep(request: Request):
        """Write the differing files ``{paths}`` (default every differing one) again
        from the signed build of the installed version; without ``paths``, also install
        the native runtime again when files of it differ
        (``setup_llama.repair.repair_runtime``).
        OWNER-only. Returns ``{repaired: true, files, failed, runtime, result}``
        (``runtime`` the runtime repair's result, its ``error`` and ``fix``
        path-scrubbed, or None with ``paths`` given) or ``{repaired: false, error}``, with
        ``runtime`` too when the release files could not be repaired."""
        from localm import integrity
        from localm.bugreport import LocalmError
        _integrity_owner(request, "Repairing files")
        paths = _integrity_paths(await _integrity_body(request))
        fmt = _hs.path_formatter(request)
        why = await asyncio.to_thread(integrity.refusal, paths, repairing=True)
        if why:
            return {"repaired": False, "error": fmt(why)}
        async def runtime_repair():
            if paths is not None:
                return None
            from localm.setup_llama.repair import repair_runtime
            rt = await asyncio.to_thread(_probes_held, repair_runtime)
            return {**rt, **{k: fmt(rt[k]) for k in ("error", "fix", "note")
                             if rt[k] is not None}}

        try:
            res = await asyncio.to_thread(integrity.repair, paths)
        except integrity.IntegrityError as e:
            from localm.debuglog import logger
            logger.warning("integrity: the repair was refused: %s", e)
            return {"repaired": False, "error": "Nothing was repaired; the log says why.",
                    "runtime": await runtime_repair()}
        except LocalmError as e:
            return {"repaired": False, "error": fmt(format_localm_error(e)),
                    "runtime": await runtime_repair()}
        failed = [{"path": f["path"], "reason": fmt(f["reason"])} for f in res["failed"]]
        return {"repaired": True, "files": res["repaired"], "failed": failed,
                "runtime": await runtime_repair(),
                "result": await asyncio.to_thread(integrity.run)}

    # -----------------------------------------------------------------------
    #  Update rollback: restore the previous build (owner-only)
    # -----------------------------------------------------------------------
    # Both routes are gated on the same owner check as the admin_only settings in
    # routes/config.py: open mode is the trusted local owner
    # and passes; a key must hold scopes.ADMIN. Neither route runs a signature or
    # an anti-rollback check.

    @app.get("/api/update/rollback",
             dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def update_rollback_info_ep(request: Request):
        """Whether a rollback is possible and which build it would restore.
        Read-only: it never rolls anything back, and never creates the updates dir.
        Returns ``{available, backup, version, current, reinstall}``; ``backup`` is
        path-scrubbed for a caller other than the local operator. Requires the
        config-read scope; performing the rollback is ``POST /api/update/rollback``."""
        from localm import updater
        info = await asyncio.to_thread(updater.rollback_info)
        if info.get("backup") is not None:
            info["backup"] = _hs.path_formatter(request)(info["backup"])
        return info

    @app.post("/api/update/rollback",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def update_rollback_ep(request: Request):
        """Go back to the version the last update replaced, then restart in place
        so its code loads. Needs an owner (admin) key (403 otherwise).

        When there is an update backup, it is restored: every part the update
        replaced, the same as the CLI (the files, the virtual environment as it
        was before the update's dependency step, the native runtime and the
        components).

        An update carried out by the program its build ships leaves no backup.
        The version it replaced is then installed again as a chosen release
        (``reinstall`` in ``updater.rollback_info``). That answers as
        ``/api/update/apply`` with a version does, including
        ``needs_confirmation`` "processes" or "unverified"; the optional JSON
        body ``{allow_unverified, sha256}`` confirms an unverified build.

        A reply that restored or installed it says ``applied: true``. It is never
        path-scrubbed, neither the ``backup`` path nor error texts. Answers 409
        when there is no usable backup or an update or rollback is already
        running, and 500 when the restore failed partway (the backup is kept)."""
        from localm import updater
        from localm.bugreport import LocalmError
        if not _hs.caller_is_operator(request):
            raise HTTPException(
                403, "Rolling the install back to the previous build requires an "
                "owner (admin) key: it replaces the running code with an earlier "
                "version, which can put back a fixed defect.")
        # Read the target version before restoring, so the reply can name what it put
        # back. rollback_info() is read-only and never calls rollback_last.
        back = await asyncio.to_thread(updater.rollback_info)
        if back.get("reinstall"):
            import json as _json
            raw = await request.body()
            try:
                body = _json.loads(raw) if raw.strip() else {}
            except (ValueError, RecursionError):
                raise HTTPException(400, "The request body is not valid JSON.") from None
            if not isinstance(body, dict):
                raise HTTPException(400, "The request body must be a JSON object.")
            res = await _apply_selected(request, {
                "version": back["version"],
                **{k: body[k] for k in ("allow_unverified", "sha256") if k in body}})
            if not res.get("applied") and not res.get("needs_confirmation"):
                raise HTTPException(500, res.get("error") or res.get("reason")
                                    or f"{back['version']} could not be installed")
            return res
        target_version = back.get("version")
        try:
            res = await asyncio.to_thread(_probes_held, updater.rollback_last)
        except LocalmError as e:
            if e.stage == updater.ROLLBACK_INCOMPLETE:
                from localm.debuglog import logger
                logger.error("update rollback failed partway; the install may be "
                             "half-restored and the backup is kept: %s: %s",
                             e.summary, e.reason)
                raise HTTPException(
                    500, f"The rollback failed partway, so the install may be "
                         f"half-restored. The backup was kept for manual recovery. "
                         f"Details: {format_localm_error(e)}") from e
        # A precondition failure, so nothing was touched: there is no backup, the backup
        # is incomplete, or an update/rollback already holds the single-flight lock. Kept distinct
        # from the partial-restore case below, where the install HAS been modified.
            raise HTTPException(409, format_localm_error(e)) from e
        except Exception as e:
        # _apply_update.rollback reports a PARTIAL restore by raising, listing which
        # restores failed, and keeps the backup for manual recovery. The install may
        # now be half-restored, so the error is surfaced verbatim and logged. Broad
        # catch: any exception here leaves the same half-applied install.
            from localm.debuglog import logger
            logger.error("update rollback failed partway; the install may be "
                         "half-restored and the backup is kept: %s", e)
            raise HTTPException(
                500, f"The rollback failed partway, so the install may be "
                     f"half-restored. The backup was kept for manual recovery. "
                     f"Details: {e}") from e
        # Only now: the restore completed, so re-exec into it. Same port pinning as
        # /v1/server/restart, so the GUI's reconnect overlay finds the new process.
        res["wait"] = await asyncio.to_thread(_hs._restart_notice, app,
                                              owner=_hs.caller_is_operator(request))
        _request_restart(port=getattr(app.state, "instance_port", None),
                         instance_id=getattr(app.state, "instance_id", None))
        res["restarting"] = True
        res["applied"] = True
        res["version"] = target_version
        return res
