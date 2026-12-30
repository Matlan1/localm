# SPDX-License-Identifier: AGPL-3.0-or-later
"""Telling the user what failed, saving the report, and offering to send it.
A report is uploaded only on the user's menu choice or an explicit send flag.
"""

from __future__ import annotations

import re
import webbrowser
from pathlib import Path
from typing import Optional

from localm.bugreport._common import console, MAINTAINER_EMAIL
from localm.console import markup_safe
from localm.bugreport.errors import LocalmError, RateLimitedError
from localm.bugreport.assembly import _strip_report_footer, build_sections, render_report
from localm.bugreport.persistence import split_for_upload, upload_saved_report
from localm.bugreport.attachments import (
    AttachmentRefused, load_files, file_lines, sidecar_dir, strip_file_lines)
from localm.bugreport.transport import (
    SEND_ANYWAY_EFFECT, SEND_ANYWAY_FLAG, mail_is_cut, mailto_url)
import localm.bugreport as _br


def report_failure(*, summary: str, reason: str = "",
                   error: Optional[BaseException] = None,
                   context: Optional[dict] = None,
                   interactive: bool = True,
                   assume_yes: bool = False,
                   auto_send: bool = False,
                   as_failure: bool = True,
                   open_browser=webbrowser.open,
                   prompt=None) -> Optional[Path]:
    """Say sorry (what + why), save an editable report, and offer to send it.

    Returns the saved report path (or None). ``interactive`` False (or
    ``assume_yes``) saves and points at the file without prompting or opening a
    browser - the right behaviour for unattended / scripted runs. ``as_failure``
    False is for a user-initiated report (``localm bug-report``): neutral header,
    no apology. ``auto_send`` True uploads immediately via the account-less proxy
    channel (no menu, no browser) - the caller's own explicit consent (e.g. the
    ``--send`` flag) stands in for picking option [1] interactively, so this is
    still an explicit user action, not automatic reporting. ``open_browser`` and
    ``prompt`` are injectable for tests.

    When automatic diagnostics are not allowed (``_diagnostics_allowed()``
    False: privacy mode without ``keep_diagnostics``) and ``auto_send`` is
    False, no report is built or saved unless an interactive user answers yes
    to a save prompt; otherwise this prints how to file one and returns None."""
    console.print()
    if as_failure:
        console.print(f"[bold red]Sorry - {markup_safe(summary)}.[/bold red]")
        if reason:
            console.print(f"[red]Reason:[/red] {markup_safe(reason)}")
    else:
        console.print(f"[bold]Filing a bug report:[/bold] {markup_safe(summary)}")
        if reason:
            console.print(f"[dim]{markup_safe(reason)}[/dim]")

    if not auto_send and not _br._diagnostics_allowed():
        if not _consents_to_save(interactive=interactive, assume_yes=assume_yes,
                                 prompt=prompt):
            return None

    sections = build_sections(summary, reason=reason, error=error, context=context)
    text = render_report(sections)
    path = _br.save_report(text, sections=sections)
    if path is not None:
        console.print(f"[dim]A bug report was saved (edit it before sending):[/dim] {markup_safe(path)}",
                      soft_wrap=True)
    else:
        console.print("[yellow]Could not save a report file; you can still copy the "
                      "details above.[/yellow]")

    offer_to_send(summary, path, text, interactive=interactive,
                   assume_yes=assume_yes, auto_send=auto_send,
                   open_browser=open_browser, prompt=prompt)
    return path


def _consents_to_save(*, interactive: bool, assume_yes: bool, prompt) -> bool:
    """Whether to save an automatic report while diagnostics are off (privacy
    mode without ``keep_diagnostics``). True only on an explicit yes at an
    interactive prompt; otherwise prints that nothing was saved and returns
    False. Nothing is built, read or written before this returns True."""
    if interactive and not assume_yes:
        ask = prompt
        if ask is None:
            import click

            def ask(text_):  # noqa: E306
                return click.prompt(text_, default="", show_default=False)
        console.print("[dim]Privacy mode does not save bug reports on its own.[/dim]")
        try:
            answer = (ask("  Save a bug report for this error? [y/N]") or "")
        except Exception:
            # An unanswerable prompt is a no.
            # See test_privacy_mode_save_prompt_that_cannot_be_answered_saves_nothing.
            answer = ""
        if answer.strip().lower() in ("y", "yes"):
            return True
    console.print("[dim]Privacy mode: no bug report was saved. Run[/dim] "
                  "[bold]localm bug-report[/bold] [dim]to file one, or turn on "
                  "\"Keep diagnostics for bug reports\" to keep these automatically.[/dim]")
    return False


def offer_to_send(summary: str, path: Optional[Path], text: str, *,
                   interactive: bool = True, assume_yes: bool = False,
                   auto_send: bool = False, send_anyway: bool = False,
                   open_browser=webbrowser.open, prompt=None,
                   kind: str = "bug", command: str = "localm bug-report") -> Optional[bool]:
    """Offer to send an ALREADY-BUILT, already-saved report (upload / email /
    self), or send it immediately with ``auto_send``.

    Split out of report_failure so it is the ONE send flow shared by every
    producer - report_failure (automatic crash/LocalmError reports, built via
    build_report) and the ``localm bug-report`` CLI (user-composed reports,
    built via save_user_report) - rather than two copies that can drift on
    retry/rate-limit/failure handling. *text* is the in-memory report
    body (used when *path* is None because the save itself failed); when a
    file exists, the sent title and body are read from it after the channel is
    picked, and again before each retry, so a user's edits are what gets sent, and
    nothing is sent when the file cannot be read.

    *send_anyway* sends at once, as *auto_send* does, and is the person's
    consent to send this one report while Network access is off. In the
    interactive menu, a send refused because Network access is off asks in
    place whether to send it anyway (default no). *kind* is ``bug`` or one of
    ``FEEDBACK_KINDS`` and *command* the command named in a hint to run it again.

    Returns, for *auto_send* or *send_anyway*, True when the report was sent and
    False when it was not; None otherwise."""
    up_url, up_token = _br.upload_config()
    can_upload = up_url is not None

    if auto_send or send_anyway:
        return _auto_send(summary, path, text, can_upload, up_url, up_token,
                          send_anyway=send_anyway, kind=kind, command=command)

    if not interactive or assume_yes:
        if can_upload:
            console.print(
                f"[dim]Run[/dim] [bold]{command} --send[/bold] [dim]to send it now "
                "(no GitHub account needed) - or email/Discord it yourself.[/dim]")
        else:
            console.print(f"[dim]Send it to the maintainer ({MAINTAINER_EMAIL}) by email or "
                          "Discord.[/dim]")
        return

    console.print("How would you like to send it (edit the file first if you want)?")
    # Map the displayed number -> action, so an extra "send now" option when an
    # upload endpoint is configured does not renumber the always-present channels
    # (email is [2], self [3] regardless of the upload option).
    actions = {}
    listed = _listed_files(path, text)
    if can_upload:
        console.print("  [1] Send to the maintainer now  "
                      f"[dim](public: {markup_safe(_what_is_public(path, text, listed))} - no GitHub "
                      "account needed)[/dim]", soft_wrap=True)
        actions["1"] = "upload"
    console.print("  [2] Email the maintainer  [dim](opens your mail app, works anywhere)[/dim]")
    console.print(f"  [3] I'll send it myself   [dim](Discord / email to {MAINTAINER_EMAIL})[/dim]")
    console.print("  [Enter] not now")
    actions.update({"2": "email", "3": "self"})

    ask = prompt
    if ask is None:
        import click
        def ask(text_):  # noqa: E306
            return click.prompt(text_, default="", show_default=False)
    choice = (ask("  Pick a number") or "").strip()
    action = actions.get(choice, "none")

    # When the file save failed (path is None) the channels still work off the
    # in-memory text, but messages must not claim a file exists - say where the
    # report actually is, honestly ("we do not hide problems").
    where = (str(path) if path is not None
             else "the text above (it could not be saved to a file)")

    try:
        if action == "upload":
            _upload_with_retries(summary, path, text, up_url, up_token, ask, where, kind)
        elif action == "email":
            report = _read_report(summary, path, text, where)
            if report is None:
                return
            from localm import procs
            procs.open_for_user(open_browser, mailto_url(*report, kind=kind))
            console.print(f"[green]Opened your mail app to {MAINTAINER_EMAIL}.[/green]")
            if path is not None and mail_is_cut(report[1]):
                console.print("[yellow]Your mail holds only the start of the report. Attach this "
                              f"file: {markup_safe(path)}[/yellow]", soft_wrap=True)
            _say_files_stay(path)
        elif action == "self":
            console.print(f"[dim]Thanks. Send {markup_safe(where)} to {MAINTAINER_EMAIL} or on "
                          "Discord when you can.[/dim]", soft_wrap=True)
            _say_files_stay(path)
        else:
            console.print("[dim]No report sent. It is saved if you change your mind.[/dim]")
    except Exception:
        console.print("[yellow]Could not open that automatically - the report is at "
                      f"{markup_safe(where)}.[/yellow]", soft_wrap=True)


_FILE_ENTRY = re.compile(r"^- (.+?) \([^,()]+, (\d+) bytes,")


def _listed_files(path: Optional[Path], text: str = "") -> list:
    """``(name, bytes)`` of each file the report at *path* lists (*text* when no file
    was saved), in report order."""
    try:
        body = path.read_text(encoding="utf-8") if path is not None else text
    except (OSError, UnicodeDecodeError):
        return []
    out = []
    for line in file_lines(body):
        m = _FILE_ENTRY.match(line)
        if m:
            out.append((m.group(1), int(m.group(2))))
    return out


def _file_count(listed: list) -> str:
    return f"{len(listed)} file" + ("" if len(listed) == 1 else "s")


def _file_list(listed: list) -> str:
    return ", ".join(f"{name} ({size // 1024 or 1} KB)" for name, size in listed)


def _lengths(path: Optional[Path], body: str) -> tuple:
    """``(issue characters, characters that go as files, names of those files)``
    of the report *body* saved at *path*."""
    issue_text, parts = split_for_upload(path, body)
    issue = len(strip_file_lines(_strip_report_footer(issue_text)))
    return (issue, sum(len(p.data.decode("utf-8", "replace")) for p in parts),
            [p.name for p in parts])


def _what_is_public(path: Optional[Path], text: str, listed: list) -> str:
    """The menu's words for what a send of the report makes public."""
    try:
        body = path.read_text(encoding="utf-8") if path is not None else text
    except (OSError, UnicodeDecodeError):
        return "the report"
    issue, in_files, _names = _lengths(path, body)
    said = f"{issue} characters in the issue"
    if in_files:
        said += f", {in_files} as files (in the issue if the server cannot store them)"
    if listed:
        said += f" and your {_file_count(listed)}: {_file_list(listed)}"
    return said


def _say_what_goes(path: Optional[Path], body: str) -> None:
    """Before an upload: how long the report is, what goes as files and where it is."""
    issue, in_files, names = _lengths(path, body)
    names += [name for name, _size in _listed_files(None, body)]
    said = f"Sending {issue + in_files} characters: {issue} in the public issue"
    if names:
        said += f", {in_files} as files ({', '.join(names)})"
    if path is not None:
        said += f". Report: {path}"
    console.print(f"[dim]{markup_safe(said)}[/dim]", soft_wrap=True)


def _say_files_sent(path: Optional[Path], body: str) -> None:
    """Before an upload: name the files that go with the report and where they are."""
    listed = _listed_files(None, body)
    if not listed:
        return
    where = f" from {sidecar_dir(path)}" if path is not None else ""
    console.print(f"[yellow]Uploading {_file_count(listed)} with the report{markup_safe(where)}: "
                  f"{markup_safe(_file_list(listed))}[/yellow]", soft_wrap=True)


def _say_files_stay(path: Optional[Path]) -> None:
    """After a report goes by email or by hand: say where its files are, which an email
    does not carry, when it has any."""
    if path is None:
        return
    folder = sidecar_dir(path)
    if folder.is_dir():
        console.print("[yellow]The files of this report are not part of an email. Attach the files "
                      f"in {markup_safe(str(folder))} yourself.[/yellow]", soft_wrap=True)


def _send_anyway_offer(command: str = "localm bug-report") -> str:
    """The line naming ``<command> --send-anyway`` after a send refused
    because Network access is off."""
    return (f"[dim]To send this one report anyway, run[/dim] [bold]{command} "
            f"{SEND_ANYWAY_FLAG}[/bold][dim]. {SEND_ANYWAY_EFFECT}[/dim]")


def _auto_send(summary: str, path: Optional[Path], text: str,
               can_upload: bool, up_url, up_token, *, send_anyway: bool = False,
               kind: str = "bug", command: str = "localm bug-report") -> bool:
    """Send the report at *path* (*text* when there is no file) straight away,
    the ``auto_send`` branch of offer_to_send; *send_anyway* is passed to
    upload_report. Nothing is sent when no endpoint
    is configured; a rate limit is waited out and retried once; every failure
    says where the report is. Returns True when the report was sent."""
    body = path.read_text(encoding="utf-8") if path is not None else text
    where = str(path) if path is not None else "the text above"
    if not can_upload:
        console.print("[yellow]No hosted send channel is configured - the report is "
                      f"saved at {markup_safe(where)}; email it to {MAINTAINER_EMAIL} "
                      "instead.[/yellow]", soft_wrap=True)
        return False
    files = _saved_files(path, body)
    if files is None:
        return False
    _say_what_goes(path, body)
    _say_files_sent(path, body)
    try:
        res = upload_saved_report(summary, path, body, files, url=up_url, token=up_token,
                                  send_anyway=send_anyway, kind=kind)
    except RateLimitedError as e:
        import time as _time
        console.print(f"[yellow]Rate limited. Retrying in {e.retry_after}s...[/yellow]")
        _time.sleep(e.retry_after)
        try:
            res = upload_saved_report(summary, path, body, files, url=up_url, token=up_token,
                                      send_anyway=send_anyway, kind=kind)
        except LocalmError as e2:
            console.print(f"[yellow]Still could not send it.[/yellow] "
                          f"{e2.hint or e2.reason}")
            console.print(f"[dim]The report is at {where} - email it to "
                          f"{MAINTAINER_EMAIL} instead.[/dim]")
            return False
    except LocalmError as e:
        console.print(f"[yellow]Could not send it.[/yellow] {markup_safe(e.hint or e.reason)}")
        if e.stage == "network_off":
            console.print(_send_anyway_offer(command), soft_wrap=True)
        console.print(f"[dim]The report is at {where} - email it to "
                      f"{MAINTAINER_EMAIL} instead.[/dim]")
        return False
    _print_sent(res)
    return True


def _saved_files(path: Optional[Path], body: str):
    """The files saved beside the report *path* that *body* still lists, or None after
    saying so when they cannot be read or the report lists one that is not saved, so
    nothing is sent. Empty when no file was saved and the text lists no file."""
    try:
        if path is None:
            if file_lines(body):
                raise AttachmentRefused(
                    "The report could not be saved with its files, so it cannot upload them. "
                    "Attach them again.")
            return []
        return load_files(path, body, require_all=True)
    except AttachmentRefused as e:
        console.print(f"[yellow]Nothing was sent. {markup_safe(e.reason)}[/yellow]", soft_wrap=True)
        return None


def _print_sent(res) -> None:
    """Confirm an upload, with the tracking link the proxy returned when there is one."""
    link = res.get("url") if isinstance(res, dict) else None
    console.print("[green]Sent to the maintainer.[/green]"
                  + (f" Tracking issue: {markup_safe(link)}" if link else ""))
    if isinstance(res, dict) and res.get("inline"):
        console.print("[yellow]The server could not take files, so the whole report is in the "
                      "issue's text.[/yellow]", soft_wrap=True)


def _read_report(summary: str, path: Optional[Path], text: str, where: str):
    """The ``(title, body)`` to send: *summary* and *text* when no file was saved,
    else the saved file's text and the title in its own H1. Returns None after
    saying so when the file cannot be read, so nothing is sent."""
    if path is None:
        return summary, text
    try:
        body = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        console.print("[yellow]The saved report could not be read, so nothing was sent: "
                      f"{markup_safe(where)}.[/yellow]", soft_wrap=True)
        return None
    return _br.report_title_from_markdown(body), body


def _upload_with_retries(summary: str, path: Optional[Path], text: str, up_url, up_token,
                         ask, where: str, kind: str = "bug") -> None:
    """Upload the report for the menu's send choice, read afresh for each attempt
    by _read_report. A rate limit is waited out and retried once; any other failure
    says where the report is and is retried only when the user answers yes, for at
    most three attempts in all. A send refused because Network access is off
    asks once whether to send this report anyway (default no)."""
    attempt = 0
    send_anyway = False
    while True:
        attempt += 1
        report = _read_report(summary, path, text, where)
        if report is None:
            return
        files = _saved_files(path, report[1])
        if files is None:
            return
        _say_what_goes(path, report[1])
        _say_files_sent(path, report[1])
        try:
            res = upload_saved_report(report[0], path, report[1], files, url=up_url,
                                      token=up_token, send_anyway=send_anyway, kind=kind)
            _print_sent(res)
            break
        except RateLimitedError as e:
            # Rate limited: wait the server-advised delay and retry ONCE
            # automatically rather than making the tester re-run the command.
            import time as _time
            msg = e.hint or "The bug-report server is rate limiting."
            console.print(f"[yellow]{msg} Retrying in {e.retry_after}s...[/yellow]")
            _time.sleep(e.retry_after)
            if attempt >= 2:
                console.print(f"[yellow]Still rate limited.[/yellow] The report "
                              f"is at {where} - email it to {MAINTAINER_EMAIL}.")
                break
            continue
        except LocalmError as e:
            # A failed send must never look like success: say WHERE it
            # failed, keep the file, and offer to retry.
            console.print(f"[yellow]Could not send it.[/yellow] {e.hint or e.reason}")
            console.print(f"[dim]The report is saved at {where}.[/dim]")
            if e.stage == "network_off" and not send_anyway:
                console.print(f"[dim]{SEND_ANYWAY_EFFECT}[/dim]")
                anyway = (ask("  Send this one report anyway? [y/N]") or "")
                if anyway.strip().lower() in ("y", "yes"):
                    send_anyway = True
                    attempt = 0
                    continue
            if attempt >= 3 or e.stage in ("not_filed", "network_off"):
                console.print(f"[dim]Email it to {MAINTAINER_EMAIL} when you can.[/dim]")
                break
            again = (ask("  Retry sending now? [y/N]") or "").strip().lower()
            if again in ("y", "yes"):
                continue
            console.print(f"[dim]Not retried - email {where} to "
                          f"{MAINTAINER_EMAIL} when you can.[/dim]")
            break
