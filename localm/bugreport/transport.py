# SPDX-License-Identifier: AGPL-3.0-or-later
"""The mailto link and the upload channel: the configured endpoint, the POST to
the bug-report proxy, and the diagnosis of a failed upload.
"""

from __future__ import annotations

import re
import time
import urllib.parse
from typing import Optional, Sequence

from localm.bugreport._common import MAINTAINER_EMAIL
from localm.bugreport.errors import LocalmError, RateLimitedError
from localm.bugreport.assembly import _strip_report_footer
from localm.bugreport.attachments import strip_file_lines
import localm.bugreport as _br


# Cap on the mailto body, which mail clients and some browsers truncate: the
# prefilled body is a short pointer and the full detail lives in the saved file
# the user attaches or pastes.
_MAX_PREFILL_BODY = 1500


def _truncate_body(body: str) -> str:
    if len(body) <= _MAX_PREFILL_BODY:
        return body
    return body[:_MAX_PREFILL_BODY] + "\n\n... (truncated - see the saved report file)"


def mail_is_cut(body: str) -> bool:
    """True when ``mailto_url`` puts only the start of *body* into the mail."""
    return len(_br._scrub_secrets(body)) > _MAX_PREFILL_BODY


def mailto_url(summary: str, body: str, kind: str = "bug") -> str:
    """A ``mailto:`` link to MAINTAINER_EMAIL whose subject (prefixed
    ``localm <kind>:``) and body are *summary* and *body* after ``_scrub_secrets``, the body truncated to
    ``_MAX_PREFILL_BODY`` characters."""
    summary = _br._scrub_secrets(summary)
    body = _br._scrub_secrets(body)
    q = urllib.parse.urlencode(
        {"subject": f"localm {kind}: {summary}", "body": _truncate_body(body)},
        quote_via=urllib.parse.quote)
    return f"mailto:{MAINTAINER_EMAIL}?{q}"


# --------------------------------------------------------------------------- #
#  Upload channel: file the report as a GitHub issue WITHOUT a tester account  #
#                                                                              #
#  The app POSTs the (user-reviewed) report to a configured endpoint - the     #
#  localm bug-report proxy, a small Cloudflare Worker that holds a fine-grained #
#  GitHub token SERVER-SIDE and creates the issue. No token ships in the app,   #
#  the token can only file issues through the rate-limited proxy (never read    #
#  the repo), and it rotates at the proxy without re-shipping. See              #
#  tools/bugreport-proxy/. Uploading is ALWAYS explicit (a user action), never  #
#  automatic - a crash report is only saved to a file.                         #
# --------------------------------------------------------------------------- #

def refuse_when_network_off(what: str, *, exempt: bool, update: bool = False) -> None:
    """Raise LocalmError (stage ``network_off``) when ``net_mode`` is ``off``
    and *exempt* is False; *what* says what was not done. An unreadable config
    resolves to ``off`` (``config.network_mode``), so it refuses too. Every
    request to the localm proxy passes here before a connection is opened.
    The error's ``reason`` is the remedy and its ``hint`` the whole refusal;
    *update* names the update channel's own switch in both. When the config
    file could not be read, both name that file instead of the switch."""
    if exempt:
        return
    from localm import config
    mode, unreadable = config.network_mode_checked()
    if mode == "off" and unreadable:
        text = config.net_off_unreadable_config_refusal(what)
        raise LocalmError(text, reason=text, stage="network_off", hint=text)
    if mode == "off":
        raise LocalmError(
            config.net_off_lead(what),
            reason=config.NET_OFF_UPDATE_REMEDY if update else config.NET_OFF_REMEDY,
            stage="network_off",
            hint=(config.net_off_update_refusal(what) if update
                  else config.net_off_refusal(what)))


def upload_config() -> tuple:
    """(url, token) for the upload channel from config, or (None, None) when not
    configured. The token is an optional shared secret. Never raises."""
    try:
        from localm.config import load_config
        cfg = load_config()
        url = (cfg.get("bugreport_upload_url") or "").strip() or None
        token = (cfg.get("bugreport_upload_token") or "").strip() or None
        return url, token
    except Exception:
        return None, None


def upload_available() -> bool:
    """True when an upload endpoint is configured (the GUI uses this to decide
    whether to offer a 'Send to maintainer' button)."""
    return _br.upload_config()[0] is not None


def _retry_after_from(headers, body_text) -> int:
    """Best-effort retry delay (seconds) for a 429: the ``Retry-After`` response
    header, else a ``retry_after`` field in the JSON body, else a 30s default."""
    val = None
    try:
        if headers is not None:
            val = headers.get("Retry-After")
    except Exception:
        # Header access is best-effort; a missing/odd header just falls through to
        # the body/default below - never let it break the (already-failed) upload.
        val = None
    if val:
        try:
            return max(1, int(str(val).strip()))
        except (TypeError, ValueError):
            pass
    if body_text:
        try:
            import json as _json
            obj = _json.loads(body_text)
            if isinstance(obj, dict) and obj.get("retry_after"):
                return max(1, int(obj["retry_after"]))
        except Exception:
            # A non-JSON or malformed body simply yields the default delay.
            pass
    return 30


def _classify_url_error(exc) -> tuple:
    """(stage, hint) diagnosing WHERE a failed upload broke, from the ACTUAL error
    only - we never contact a third-party host to test connectivity (offline-first
    + privacy). ``stage`` is offline_or_dns / tls / timeout / unreachable / unknown;
    ``hint`` is a friendly, actionable line (the caller adds the "report is saved /
    email it" part)."""
    import socket
    import ssl

    # A urllib URLError wraps the real cause in .reason (usually an OSError); unwrap
    # so isinstance checks see gaierror/SSLError/timeout, not the URLError shell.
    reason = getattr(exc, "reason", None)
    inner = reason if isinstance(reason, BaseException) else exc

    if isinstance(inner, socket.gaierror):
        return ("offline_or_dns",
                "Could not look up the bug-report server's address. You may be "
                "offline, or a DNS/network setting is blocking the connection.")
    if isinstance(inner, ssl.SSLError):
        return ("tls",
                "A secure (TLS) connection to the bug-report server could not be "
                "established.")
    if isinstance(inner, (TimeoutError, socket.timeout)):
        return ("timeout",
                "The bug-report server did not respond in time. It may be slow or "
                "temporarily unreachable.")
    if isinstance(inner, ConnectionError):
        return ("unreachable",
                "Reached the network but could not connect to the bug-report "
                "server. It may be down, or a firewall/proxy is blocking it.")
    if isinstance(inner, OSError):
        txt = str(getattr(inner, "strerror", "") or inner).lower()
        if "unreachable" in txt or "not known" in txt or "no address" in txt:
            return ("offline_or_dns",
                    "The network appears to be unavailable (could not reach the "
                    "bug-report server). Check your internet connection.")
        return ("unreachable",
                "Could not connect to the bug-report server. It may be down, or a "
                "firewall/proxy is blocking it.")
    return ("unknown",
            "The report could not be sent for an unexpected reason.")


def _says_not_filed(text) -> bool:
    """True when a proxy reply body is JSON carrying ``"filed": false``."""
    import json as _json
    try:
        reply = _json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return False
    return isinstance(reply, dict) and reply.get("filed") is False


def _not_filed_error(status, detail=None) -> LocalmError:
    """The failure for a report the proxy received and did not file, stage ``not_filed``;
    stage ``attachment_rejected`` when the reply *detail* says a file was the reason."""
    import json as _json
    try:
        reply = _json.loads(detail) if detail else None
    except (TypeError, ValueError, RecursionError):
        reply = None
    if isinstance(reply, dict) and reply.get("reason") == "quota":
        return _storage_full_error(status)
    if isinstance(reply, dict) and re.search(r"\b(?:picture|file)s?\b", str(reply.get("error", ""))):
        return LocalmError(
            "the bug-report server could not use a file of the report",
            reason=f"HTTP {status}: {str(reply.get('error'))[:200]}",
            stage="attachment_rejected",
            hint=("The bug-report server could not use a file of this report, so nothing "
                  "was filed. Send it again; if it fails again, remove the file or send the "
                  f"saved report by email to {MAINTAINER_EMAIL}."))
    return LocalmError(
        "the bug-report server did not file the report",
        reason=f"HTTP {status}: not filed",
        stage="not_filed",
        hint=("The bug-report server received the report but did not file it, "
              "because it is missing the sections localm writes into every report. "
              f"Send the saved report by email to {MAINTAINER_EMAIL} instead."))


def _urllib_opener(u, data, hdrs, to):
    """``(status, text)`` of one request: a POST of *data*, or a GET when *data* is None.
    Raises LocalmError (stage ``server_rejected``, ``not_filed``, ``attachment_rejected`` or
    a network stage) for a failure and RateLimitedError for a 429."""
    import urllib.error
    import urllib.request

    from localm.http_ssl import read_bounded, verified_urlopen

    req = urllib.request.Request(u, data=data, headers=hdrs,
                                 method="POST" if data is not None else "GET")
    try:
        # verified_urlopen (see localm/http_ssl.py): this is the very path
        # the setup-llama failure message tells the user to use to report
        # it, so it must work under the same conditions setup-llama does.
        with verified_urlopen(req, timeout=to) as resp:
            return resp.status, read_bounded(resp).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            # The error body is best-effort extra context; if it cannot be
            # read we still raise the failure below (with an empty detail),
            # so the rejection is never hidden.
            pass
        if e.code == 429:
            raise RateLimitedError(
                _retry_after_from(getattr(e, "headers", None), detail),
                reason=detail) from None
        if _says_not_filed(detail):
            raise _not_filed_error(e.code, detail) from None
        raise LocalmError(
            "the bug-report server rejected the upload",
            reason=f"HTTP {e.code}: {detail}".strip(),
            stage="server_rejected",
            hint=(f"The bug-report server received the report but rejected it "
                  f"(HTTP {e.code}). This is likely a temporary server-side "
                  f"issue, not your connection.")) from None
    except (urllib.error.URLError, OSError) as e:
        stage, hint = _classify_url_error(e)
        raise LocalmError("could not reach the bug-report server",
                          reason=str(getattr(e, "reason", e)),
                          stage=stage, hint=hint) from None


#: The sentence shown when the server's file storage is at its limit.
STORAGE_FULL_HINT = ("The bug-report server is not storing files right now (its free storage "
                     "limit is reached). Remove the files and send again: a report without "
                     "files still sends.")


def _storage_full_error(status) -> LocalmError:
    """The failure for a send the server refused because its file storage is full, stage
    ``attachments_full``; nothing was filed."""
    return LocalmError("the bug-report server is not storing files right now",
                       reason=f"HTTP {status}: file storage is full", stage="attachments_full",
                       hint=STORAGE_FULL_HINT)


#: What a "Send anyway" choice does, said wherever it is offered.
SEND_ANYWAY_EFFECT = ("Send anyway makes one connection to the bug-report server to "
                      "send this report only. Network access stays off.")

#: The ``localm bug-report`` flag that sends one report while Network access is off.
SEND_ANYWAY_FLAG = "--send-anyway"


def upload_report(title: str, body: str, *, url: Optional[str] = None,
                  token: Optional[str] = None, timeout: float = 15.0,
                  opener=None, send_anyway: bool = False, kind: str = "bug",
                  attachments: Sequence = ()) -> dict:
    """POST a user-reviewed report to the upload endpoint and return its JSON
    response (e.g. ``{"url": "<issue url>"}``).

    Only the report text (plus an optional shared secret) is sent; the GitHub
    token lives at the proxy. Raises :class:`LocalmError` on any failure - no
    endpoint, ``net_mode`` off (stage ``network_off``, raised before *opener*
    is called), a network error, a non-2xx response, or a reply that says the
    report was not filed (``"filed": false``, stage ``not_filed``) - so a failed
    send is NEVER
    reported as success (we do not hide problems). *send_anyway* True is the
    person's consent, given for this one report, to send it while ``net_mode``
    is off; nothing is written to the config. *kind* one of ``FEEDBACK_KINDS`` is
    sent as the request's ``type``; a bug report sends no type. *attachments* are
    ``Attachment`` files (pictures and text files): each is uploaded to the server first
    (one request each, the keys kept for a retry), then the report names them, and the
    lines that list them (``attachments.file_lines``) are taken out of the text that
    is filed; a server that cannot store files fails the send with stage
    ``attachments_unsupported`` before anything is filed, and one deadline
    (``send_budget_s``) bounds the whole send, so nothing is filed after it. *opener* is injectable for tests (defaults to urllib)."""
    import json as _json

    # Scrub the title at the upload boundary: it becomes a PUBLIC GitHub issue
    # title, and callers pass the user's raw summary / description first line
    # (report_failure, inference/routes/admin.py). This is the single choke
    # point every uploaded title flows through, so scrubbing here covers every
    # caller. Idempotent; no-ops on empty text.
    title = _br._scrub_secrets(title)

    # The same, for the body's trailing edit-disclaimer: every caller here
    # (report_failure's auto_send/interactive-upload, inference/routes/admin.py)
    # gathers *body* from build_report()'s output or the saved file, both of
    # which carry "you can edit anything above before sending" - true right up
    # until this exact call sends it. Stripped here, the one choke point every
    # uploaded body flows through, so it can never reach a PUBLIC GitHub issue.
    body = strip_file_lines(_strip_report_footer(body or ""))

    # Fill each of url/token from config independently when not explicitly passed,
    # so an explicit token does not suppress loading the url from config (and vice
    # versa).
    if url is None or token is None:
        cfg_url, cfg_token = _br.upload_config()
        if url is None:
            url = cfg_url
        if token is None:
            token = cfg_token
    if not url:
        raise LocalmError("no upload endpoint is configured",
                          reason="set bugreport_upload_url to enable the Send channel",
                          stage="no_endpoint",
                          hint="No bug-report server is configured in this build, so "
                               "the report cannot be filed automatically.")
    refuse_when_network_off("the report was not sent", exempt=send_anyway is True)
    if send_anyway is True:
        import logging

        from localm import config
        if config.network_mode() == "off":
            logging.getLogger("localm").info(
                "bugreport: sending one report on the person's Send anyway choice; "
                "the Network access setting is unchanged")
    message: dict = {"title": (title or "localm bug report")[:200], "body": body or ""}
    if kind != "bug":
        message["type"] = kind
    pictures = list(attachments)
    deadline = time.monotonic() + send_budget_s(pictures) if pictures else None
    if opener is None:
        opener = _urllib_opener
    if pictures:
        message["attachments"] = _upload_files(pictures, url, token, opener, timeout, deadline)
    payload = _json.dumps(message).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "localm-bugreport"}
    if token:
        headers["X-Localm-Token"] = token

    _check_deadline(deadline)
    try:
        status, raw = opener(url, payload, headers, _call_timeout(timeout, deadline))
        result = _read_upload_reply(status, raw, title)
    except LocalmError as e:
        if pictures and e.stage == "attachment_rejected":
            _forget_files(url, pictures)
        raise
    if pictures:
        _forget_files(url, pictures)
    return result


def _read_upload_reply(status, raw, title) -> dict:
    """The result dict of the proxy reply (*status*, *raw*) to a report; raises
    LocalmError for a rejection or a report that was not filed, RateLimitedError for a 429."""
    import json as _json
    if int(status) == 429:
        raise RateLimitedError(_retry_after_from(None, raw), reason=str(raw)[:300])
    if not (200 <= int(status) < 300):
        if _says_not_filed(raw):
            raise _not_filed_error(status, raw)
        raise LocalmError(
            "the bug-report server rejected the upload",
            reason=f"HTTP {status}: {raw[:300]}".strip(),
            stage="server_rejected",
            hint=(f"The bug-report server rejected the report (HTTP {status}). This is "
                  f"likely a temporary server-side issue, not your connection."))
    try:
        result = _json.loads(raw) if raw.strip() else {}
    except (ValueError, RecursionError):
        return {"raw": raw[:300]}
    if isinstance(result, dict) and result.get("filed") is False:
        raise _not_filed_error(status, raw)
    if isinstance(result, dict) and result.get("number") is not None:
        from localm import issue_tracker
        issue_tracker.record_filed(result["number"], title)
    return result


# --------------------------------------------------------------------------- #
#  Pictures: the capability check, the upload of each picture, one deadline.   #
# --------------------------------------------------------------------------- #

#: Seconds a send gets without pictures (``SEND_BASE_BUDGET_S``) and at most with them.
SEND_BASE_BUDGET_S = 60.0
SEND_MAX_BUDGET_S = 300.0
_SEND_BYTES_PER_S = 102_400.0

#: Server picture keys by ``(url, sha256)`` with the time they were stored. A retry after a
#: rate limit reuses them; the server drops an unfiled picture after a day.
_FILE_KEYS: dict = {}
_FILE_KEY_TTL_S = 20 * 3600.0

#: ``attachments_supported`` answers by url: ``(time read, (supported, reason), listed types)``.
_CAPABILITY: dict = {}
_CAPABILITY_TTL_S = 60.0

#: A retention sweep older than this many hours is logged.
_SWEEP_STALE_HOURS = 72

_KEY_RE = re.compile(r"^[0-9a-f]{32}$")


def send_budget_s(pictures: Sequence = ()) -> float:
    """Seconds one send may take in all: ``SEND_BASE_BUDGET_S`` without pictures, with
    pictures that plus one second per 100 KB of them, at most ``SEND_MAX_BUDGET_S``."""
    if not pictures:
        return SEND_BASE_BUDGET_S
    total = sum(len(p.data) for p in pictures)
    return min(SEND_MAX_BUDGET_S, SEND_BASE_BUDGET_S + total / _SEND_BYTES_PER_S)


def _check_deadline(deadline) -> None:
    """Raise LocalmError (stage ``timeout``) when the monotonic *deadline* has passed."""
    if deadline is not None and time.monotonic() >= deadline:
        raise LocalmError(
            "the upload did not finish in time", reason="the send passed its time budget",
            stage="timeout",
            hint=("The report and its pictures could not be sent in time, so nothing was filed. "
                  "The report is saved; send it again, or send it by email."))


def _call_timeout(timeout: float, deadline) -> float:
    """The socket timeout of one request: *timeout* without a *deadline*, else what
    is left before it."""
    if deadline is None:
        return timeout
    return max(1.0, deadline - time.monotonic())


def _status_in(err) -> Optional[int]:
    """The HTTP status a LocalmError's reason starts with (``HTTP 404: ...``), or None."""
    m = re.match(r"HTTP (\d{3})", str(getattr(err, "reason", "") or ""))
    return int(m.group(1)) if m else None


def _forget_files(url, pictures) -> None:
    for p in pictures:
        _FILE_KEYS.pop((url, p.sha256), None)


def _file_failure(status: int, text, name: str) -> LocalmError:
    """The failure for a file upload the server answered with *status*."""
    import json as _json
    if status == 507:
        return _storage_full_error(status)
    if status in (401, 404, 405, 503):
        return LocalmError(
            "the bug-report server cannot store files", reason=f"HTTP {status}",
            stage="attachments_unsupported",
            hint=("The bug-report server cannot store files, so nothing was filed. Remove the "
                  f"files, or send the saved report by email to {MAINTAINER_EMAIL}."))
    detail = ""
    try:
        shown = str(text or "")
        obj = _json.loads(shown.split(": ", 1)[1] if shown.startswith("HTTP ") else shown)
        detail = str(obj.get("error", ""))[:200] if isinstance(obj, dict) else ""
    except (ValueError, TypeError, IndexError, RecursionError):
        detail = ""
    return LocalmError(
        "the bug-report server did not accept a file", reason=f"HTTP {status}: {detail}".strip(),
        stage="attachment_rejected",
        hint=(f"The bug-report server did not accept {name}"
              + (f" ({detail})" if detail else "")
              + ", so nothing was filed. Remove it and send again."))


def _upload_files(pictures, url, token, opener, timeout, deadline) -> list:
    """Upload each picture and return the entries the report names (``key``, ``name``,
    ``mime``, ``sha256``). A picture whose key is kept from an earlier try is not sent
    again. Raises LocalmError (``attachments_unsupported``, ``attachment_rejected``, a
    network stage or ``timeout``) and RateLimitedError."""
    import json as _json
    base = url.rstrip("/") + "/attachments"
    refs = []
    for p in pictures:
        kept = _FILE_KEYS.get((url, p.sha256))
        if kept and time.monotonic() - kept[1] < _FILE_KEY_TTL_S:
            refs.append({"key": kept[0], "name": p.name, "mime": p.mime, "sha256": p.sha256})
            continue
        _check_deadline(deadline)
        headers = {"Content-Type": "application/octet-stream", "User-Agent": "localm-bugreport",
                   "X-Localm-Mime": p.mime, "X-Localm-Sha256": p.sha256, "X-Localm-Name": p.name}
        if token:
            headers["X-Localm-Token"] = token
        try:
            status, raw = opener(base, p.data, headers, _call_timeout(timeout, deadline))
        except LocalmError as e:
            code = _status_in(e)
            if e.stage == "server_rejected" and code:
                raise _file_failure(code, e.reason, p.name) from None
            raise
        if int(status) == 429:
            raise RateLimitedError(_retry_after_from(None, raw), reason=str(raw)[:300])
        if not 200 <= int(status) < 300:
            raise _file_failure(int(status), raw, p.name)
        try:
            key = _json.loads(raw).get("key")
        except (ValueError, AttributeError, RecursionError):
            key = None
        if not isinstance(key, str) or not _KEY_RE.match(key):
            raise _file_failure(502, "", p.name)
        now = time.monotonic()
        for old in [k for k, (_, at) in _FILE_KEYS.items() if now - at >= _FILE_KEY_TTL_S]:
            del _FILE_KEYS[old]
        _FILE_KEYS[(url, p.sha256)] = (key, now)
        refs.append({"key": key, "name": p.name, "mime": p.mime, "sha256": p.sha256})
    return refs


def attachments_supported(url: Optional[str] = None, token: Optional[str] = None, *,
                          opener=None, timeout: float = 5.0, kind: str = "image") -> tuple:
    """``(supported, reason)``: whether the bug-report server stores the files of *kind*
    (``"image"`` or ``"text"``), asked of its ``GET /attachments`` and remembered for
    ``_CAPABILITY_TTL_S`` seconds when the answer is definite. ``reason`` is the sentence
    shown to the person when not supported: no server configured, an older server, a server
    without storage or without that kind of file, or an answer that could not be read. With
    Network access off no connection is made and the answer is ``(True, "")``: a file can
    be attached and saved, and is checked by the server when the report is sent (Send
    anyway). With no server configured the answer is ``(True, "")`` too: the report and its
    files are saved, and sent by email or by hand from their folder. Never raises. A server whose retention sweep last ran more than
    ``_SWEEP_STALE_HOURS`` hours ago is logged."""
    import json as _json
    if url is None or token is None:
        cfg_url, cfg_token = _br.upload_config()
        url = cfg_url if url is None else url
        token = cfg_token if token is None else token
    if not url:
        return (True, "")
    try:
        refuse_when_network_off("the bug-report server was not asked about files", exempt=False)
    except LocalmError:
        return (True, "")
    hit = _CAPABILITY.get(url)
    if hit and time.monotonic() - hit[0] < _CAPABILITY_TTL_S:
        return _for_kind(hit[1], hit[2], kind)
    if opener is None:
        opener = _urllib_opener
    headers = {"User-Agent": "localm-bugreport"}
    if token:
        headers["X-Localm-Token"] = token
    try:
        status, raw = opener(url.rstrip("/") + "/attachments", None, headers, timeout)
    except LocalmError as e:
        status, raw = _status_in(e), None
        if status is None:
            return (False, "The bug-report server could not be asked whether it stores files: "
                           + (e.hint or e.summary))
    types: list = []
    reply: object = None
    if int(status) == 200:
        try:
            reply = _json.loads(raw) if raw is not None else None
        except (ValueError, TypeError, RecursionError):
            reply = None
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            return (False, "The bug-report server gave an answer about files that could not be read.")
        if reply.get("accepting") is False:
            full = reply.get("reason") == "quota"
            result = (False, "The bug-report server has reached its file storage limit for now. "
                             "Reports without files still send." if full
                      else "The bug-report server cannot store files right now.")
            _CAPABILITY[url] = (time.monotonic(), result, [], None)
            return result
        listed = reply.get("types")
        types = [t for t in listed if isinstance(t, str)] if isinstance(listed, list) else []
        age = reply.get("sweep_age_hours")
        last = reply.get("last_sweep")
        from localm.debuglog import logger
        if isinstance(age, (int, float)) and age > _SWEEP_STALE_HOURS:
            logger.warning("bug-report server: the sweep that deletes files of closed issues last "
                           "ran %s hours ago", int(age))
        elif not isinstance(age, (int, float)):
            logger.warning("bug-report server: no sweep of files of closed issues has been "
                           "recorded, so files may not be deleted")
        if isinstance(last, dict) and last.get("error"):
            logger.warning("bug-report server: the last sweep of files of closed issues failed: %s",
                           str(last.get("error"))[:200])
        result = (True, "")
    elif int(status) in (401, 404, 405, 503):
        result = (False, "The bug-report server cannot store files yet.")
    else:
        return (False, f"The bug-report server answered HTTP {int(status)} when asked about files.")
    most = reply.get("max_files") if isinstance(reply, dict) else None
    _CAPABILITY[url] = (time.monotonic(), result, types,
                        most if isinstance(most, int) else None)
    return _for_kind(result, types, kind)


def server_cannot_take(count: int, url: Optional[str] = None,
                       token: Optional[str] = None) -> bool:
    """True only when the bug-report server answered that it cannot take *count*
    text files with one report; False when it can, when none is configured and
    when it could not be asked. Never raises."""
    if url is None or token is None:
        cfg_url, cfg_token = _br.upload_config()
        url = cfg_url if url is None else url
        token = cfg_token if token is None else token
    if not url:
        return False
    supported, _reason = attachments_supported(url, token, kind="text")
    hit = _CAPABILITY.get(url)
    if not hit or time.monotonic() - hit[0] >= _CAPABILITY_TTL_S:
        return False
    return not supported or (hit[3] is not None and count > hit[3])


_KIND_TYPES = {"image": ("image/png", "image/jpeg"), "text": ("text/plain",)}


def _for_kind(result: tuple, types: list, kind: str) -> tuple:
    """*result*, the server's answer, narrowed to the files of *kind*: a server that is
    willing but does not list a mime of that kind cannot take it."""
    if not result[0]:
        return result
    wanted = _KIND_TYPES.get(kind, ())
    if wanted and not any(t in types for t in wanted):
        what = "text files" if kind == "text" else "pictures"
        return (False, f"The bug-report server cannot take {what} yet.")
    return result
