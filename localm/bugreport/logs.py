# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run's own log digest, the reason it could not be collected, and the
event-loop hang traces matched to a run.
"""

from __future__ import annotations

import localm.bugreport as _br

#: The most of a log or a freeze list a report holds: what the report window shows.
REPORT_LOG_CHARS = 4_000_000


def _find_run_log(home=None, pid=None):
    """The Path to a run's OWN log, matched by the pid embedded in the log
    filename (localm_<date>_<time>_<pid>.log), or None if none is found. For
    this process's own pid (with no *home*), the file ``debuglog.log_file_path``
    names comes first, whatever pid its name carries. With
    *pid* None, the newest log that is not this process's own.
    Shared by _recent_log_tail (below) and _classify_prior_death's raw-tail
    truncation check, so the two never disagree about WHICH file a crash's
    evidence comes from. Records this process has queued for its debug log
    file are written first (``debuglog.drain_debug_log``). Never raises."""
    import os as _os
    from pathlib import Path as _P
    from localm.debuglog import drain_debug_log, log_file_path
    drain_debug_log()
    if home is None and pid is not None and pid == _os.getpid():
        own = log_file_path()
        if own is not None and own.is_file():
            return own
    if home is None:
        from localm.debuglog import logs_dir
        d = logs_dir()
    else:
        d = _P(home) / "logs"
    if not d.is_dir():
        return None
    logs = sorted(d.glob("localm_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pid is not None:
        return next((p for p in logs if p.stem.endswith(f"_{pid}")), None)
    import os as _os
    cur = f"_{_os.getpid()}.log"
    return next((p for p in logs if not p.name.endswith(cur)), None)


# Why the log digest came back empty. An empty digest has three unrelated
# causes - no log file matched this run's pid, the file was found but could not
# be read, or the run genuinely logged nothing notable. The first two are
# FAILURES to collect and the third is a clean result, so a caller attaches one
# of these reasons and the report SAYS which happened.
_LOG_UNAVAILABLE_NO_FILE = "no log file was found for that run"
_LOG_UNAVAILABLE_CONSOLE_ONLY = ("debug logging is on but this run writes no log file "
                                 "(console only)")


def _log_failure_reason(exc: BaseException) -> str:
    """A one-line, PATH-FREE description of why reading the log failed, safe to
    put in a share-intended report.

    The obvious formattings leak the user's home directory, and therefore their
    username:

        str(exc)      "[Errno 13] Permission denied: " + the FULL absolute path
                      of the log file, which is under the user's home dir and so
                      contains their account name.                          LEAKS
        exc.filename  that same absolute path.                              LEAKS
        repr(exc)     "PermissionError(13, 'Permission denied')" - safe for
                      OSError ONLY, because its __repr__ drops the filename,
                      while a ValueError("boom " + path) reprs with the path
                      intact.

    So the reason is built from the exception CLASS NAME plus ``strerror`` - the
    OS's own errno text ("Permission denied"), which carries no path and is
    absent on non-OSError, where the class name alone is all we say. A detail
    containing a path separator is dropped outright rather than trusted, which
    makes a leak UNREPRESENTABLE. _scrub_secrets is a further backstop for the
    home-path form.
    """
    name = type(exc).__name__
    detail = getattr(exc, "strerror", None)
    if not isinstance(detail, str):
        detail = ""
    detail = detail.strip()
    # Structural guard, not a scrubber: anything path-shaped is discarded whole.
    if any(sep in detail for sep in ("/", "\\")):
        detail = ""
    reason = f"{name}: {detail}" if detail else name
    return _br._scrub_secrets(reason)[:200]


def _no_log_reason(home, pid) -> str:
    """Why no log file was found for the run: it writes none (debug logging
    names no file) when that run is this process, else no file matched."""
    import os as _os
    from localm.debuglog import debug_enabled, log_file_path
    if (home is None and pid == _os.getpid() and debug_enabled()
            and log_file_path() is None):
        return _LOG_UNAVAILABLE_CONSOLE_ONLY
    return _LOG_UNAVAILABLE_NO_FILE


def _recent_log_tail_result(home=None, pid=None, max_chars: int = REPORT_LOG_CHARS) -> tuple:
    """``(digest, unavailable_reason)`` - the digest _recent_log_tail returns,
    plus WHY it is empty when it is empty.

    At most one of the two is ever non-empty. An empty reason alongside an empty
    digest is the honest third case: the log WAS collected and simply held
    nothing notable, which needs no line in the report. Never raises."""
    try:
        chosen = _find_run_log(home, pid)
        if chosen is None:
            return "", _no_log_reason(home, pid)
        raw = chosen.read_text(encoding="utf-8", errors="replace")
        from localm._log_digest import build_digest
        return _br._scrub_secrets(build_digest(raw, max_chars=max_chars, collapse=False)), ""
    except Exception as e:
        # Swallowed: collecting a log must never break the report it is attached
        # to. The caller is TOLD instead, so an unreadable log stays
        # distinguishable from a clean one.
        return "", f"the log file could not be read ({_log_failure_reason(e)})"


def _recent_log_tail(home=None, pid=None, max_chars: int = REPORT_LOG_CHARS) -> str:
    """A digest of the crashed run's OWN log, matched by the pid embedded in the
    log filename (localm_<date>_<time>_<pid>.log): EVERY warning/error (with its
    full traceback) from the whole run, with runs of near-duplicate benign lines
    (e.g. routine ``GET /api/stats`` polling) collapsed to one line + a repeat
    count - see localm/_log_digest.py. The failure survives however much routine
    activity followed it before the report was filed. Chat content (a raw model
    reply, a memory-embed snippet, a web-tool query) is dropped by build_digest
    before this ever sees it, whatever the content itself says. Home paths are
    scrubbed. Never raises.

    Returns only the digest. A caller that renders a REPORT wants
    _recent_log_tail_result instead, so it can say why an empty digest is
    empty."""
    return _recent_log_tail_result(home, pid, max_chars)[0]


#: Seconds a hang file may have been written before the start of its run.
_HANG_START_SLACK_S = 2.0


def _hang_files(home, pid, since) -> tuple:
    """``(files, left_out, since)``: the hang files of process *pid* under *home* (None:
    this install's logs folder) written since its run started, oldest first, the others
    with the same pid, and the start of the run in epoch seconds. *since* None reads it
    from the running process *pid*; when that cannot be read it stays None and every
    file is left out."""
    from pathlib import Path as _P

    from localm.procs import started_at
    if home is None:
        from localm.debuglog import logs_dir
        d = logs_dir()
    else:
        d = _P(home) / "logs"
    if not d.is_dir() or pid is None:
        return [], [], since
    if since is None:
        since = started_at(pid)
    found = sorted((p.stat().st_mtime, p) for p in d.glob(f"hang_*_{pid}.log"))
    files = [] if since is None else [
        p for at, p in found if at >= since - _HANG_START_SLACK_S]
    return files, [p for _at, p in found if p not in files], since


def _texts(files) -> list:
    """The texts of *files*, without empty ones."""
    texts = [p.read_text(encoding="utf-8", errors="replace") for p in files]
    return [t for t in texts if t.strip()]


def _hang_file_texts(home, pid, since) -> list:
    """The texts of the run's hang files (see ``_hang_files``)."""
    return _texts(_hang_files(home, pid, since)[0])


def hang_files_left_out(home=None, *, pid=None, since=None) -> str:
    """One sentence on the freezes in hang files that carry *pid* and are not shown for
    the run that started at *since* (see ``_hang_files``): how many, and why. "" when
    there are none or the files cannot be read. Never raises."""
    from localm.bugreport.freezes import parse_freezes
    try:
        _files, others, since = _hang_files(home, pid, since)
        count = len(parse_freezes(_texts(others)))
        if not count:
            return ""
        return (f"{count} freeze record{'' if count == 1 else 's'} with the same process id "
                "left out: " + ("written before this run started" if since is not None
                                else "the start of this run could not be read"))
    except Exception:
        from localm.debuglog import logger
        logger.debug("bugreport: the left out hang files could not be read", exc_info=True)
        return ""


def run_freezes(home=None, *, pid=None, since=None) -> list:
    """The freezes of the run of process *pid* that started at *since* (``freezes.Freeze``;
    see ``_hang_files``), oldest first; [] when none was recorded or its files cannot be
    read. Never raises."""
    from localm.bugreport.freezes import parse_freezes
    try:
        return parse_freezes(_hang_file_texts(home, pid, since))
    except Exception:
        from localm.debuglog import logger
        logger.debug("bugreport: the hang files could not be read", exc_info=True)
        return []


def _recent_hang_traces_result(home=None, max_chars: int = REPORT_LOG_CHARS, *, pid=None,
                               since=None) -> tuple:
    """The freezes captured by the run being reported, from all of its hang files
    (``<logs>/hang_<date>_<pid>.log``): the newest one with its stacks, cut to
    about *max_chars*, then one line per earlier freeze
    (``freezes.render_freezes``). Home paths are scrubbed. Empty when that run
    captured no freeze. Never raises.

    Matched to the run this report is about by *pid*, the same way _recent_log_tail
    matches its log, and by *since*, the start of that run (epoch seconds; None: the
    start of the running process *pid*). A file written before it belongs to an earlier
    process with the same pid. Hang files are never pruned, so without both filters an
    ordinary report would attach whatever freeze happened to be newest, rendered under
    "## Server stall" asserting "the server froze".

    A caller that cannot name the run (no pid, or a pid that no longer runs and no
    *since*) gets nothing rather than a guess.

    Returns ``(trace, unavailable)``: *unavailable* is "" unless the trace
    could not be read or scrubbed, then a reason naming the error type only,
    and *trace* is "" (a trace is never returned unscrubbed). Never raises.
    ``_recent_hang_traces`` returns the trace alone."""
    try:
        from localm.bugreport.freezes import parse_freezes, render_freezes
        freezes = parse_freezes(_hang_file_texts(home, pid, since))
        return _br._scrub_secrets(render_freezes(freezes, max_chars, _br._scrub_secrets)), ""
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("bugreport: the hang trace could not be read or scrubbed", exc_info=True)
        return "", f"the hang trace could not be read or scrubbed ({type(e).__name__})"


def _recent_hang_traces(home=None, max_chars: int = REPORT_LOG_CHARS, *, pid=None,
                        since=None) -> str:
    """The trace of ``_recent_hang_traces_result`` alone."""
    return _recent_hang_traces_result(home, max_chars, pid=pid, since=since)[0]


def live_server_hang_trace(home=None) -> str:
    """The event-loop hang trace captured by a LIVE server of this install, for a
    user-initiated ``localm bug-report`` filed from a SEPARATE process.

    The two in-process collectors each feed _recent_hang_traces a pid they already
    know: ``save_user_report`` (GUI) matches its own ``getpid()`` because the GUI IS
    the server, and crash recovery matches the crashed run's marker pid. The
    ``localm bug-report`` CLI has neither - it is its OWN short-lived process, whose
    pid never wrote a hang trace, while the frozen server is a DIFFERENT process
    still running, so a pid-of-self match finds nothing there.

    Instead we look the server up in the live instance registry
    (``<home>/run/*.json``), keep only entries whose pid is actually alive, and
    return that server's pid-matched trace - the SAME pid-scoped _recent_hang_traces
    collection the crash path uses, just sourced from the live registry rather than
    a crash marker. With more than one live server, the most recently started one
    wins: a single, stable choice (build_report renders one hang-trace section).
    Empty when no live server captured a freeze. Never raises - a registry hiccup
    must not break filing a bug report."""
    try:
        if home is None:
            from localm.config import HOME_DIR
            home = HOME_DIR
        for pid in _live_server_pids(home):
            trace = _recent_hang_traces(home, pid=pid)
            if trace:
                return trace
        return ""
    except Exception:
        return ""


def _live_server_pids(home, *, verified: bool = False) -> list:
    """The pids of the live servers of the data folder *home* (from the
    instance registry, ``<home>/run/*.json``, kept only when the process is
    alive, and with *verified* only when its start identity matches the entry,
    so a reused pid is left out), the most recently started first. Raises when
    the registry cannot be read."""
    from localm import instances
    entries = sorted(instances.list_entries(home),
                     key=lambda e: e.get("started") or "", reverse=True)
    if verified:
        return [e["pid"] for e in entries if isinstance(e.get("pid"), int)
                and instances.entry_process_state(e)[0] == "same"]
    return [e["pid"] for e in entries
            if isinstance(e.get("pid"), int) and instances.pid_alive(e["pid"])]


def live_server_log_pid(home=None):
    """The pid of the live server of this install whose own debug log a
    ``localm bug-report`` filed from a separate process attaches: the most
    recently started live server, proven to be the process its registry entry
    describes, that has a log file, else None (no such server, none with a
    log, or the registry could not be read). Never raises."""
    try:
        if home is None:
            from localm.config import HOME_DIR
            home = HOME_DIR
        for pid in _live_server_pids(home, verified=True):
            if _find_run_log(home, pid) is not None:
                return pid
        return None
    except Exception:
        return None
