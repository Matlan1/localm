# SPDX-License-Identifier: AGPL-3.0-or-later
"""The schedule_job tool: set up a scheduled job that waits for the user."""

from __future__ import annotations

from pathlib import Path

from .base import ToolResult

_DONE = ("Nothing more to do for it, no script and no trial run. Tell the user that it waits; "
         "do not say that it is running or active.")
_STARTED = ("Nothing more to do for it, no script and no trial run. Tell the user that it is on and when "
            "it runs.")
_WHICH = ("Not set up yet: 'programs' is missing. Call this again with it: true when the task has to run "
          "anything (tests, a script, a command), false when its runs only read and change files.")
_FILES_ONLY = (" Its runs can read and change files but start nothing: no tests, no script, no "
               "command. If the task needs one, call this again now with 'programs' true; that "
               "takes the place of this job.")


def tool_schedule_job(cwd: Path, name=None, task=None, when=None, programs=None,
                      _session=None) -> ToolResult:
    """Set up a job for the session's folder (schedules.Schedules.propose). It is off
    until the user turns it on."""
    from ..schedules import Refused, when_text
    from ..schedules import when as when_of
    schedules = getattr(_session, "schedules", None)
    if schedules is None:
        return ToolResult.error("schedule_job is not available in this session.")
    if isinstance(programs, str) and programs.strip().lower() in ("true", "false"):
        programs = programs.strip().lower() == "true"
    if programs is None:
        return ToolResult.error(_WHICH)
    try:
        job, new = schedules.propose(_session, name, task, when, programs=programs)
    except Refused as e:
        return ToolResult.error(str(e))
    runs = when_text(when_of(job))
    if not new:
        return ToolResult.success(f"This job is set up already ({runs[:-1]}). " + (
            "It is on. Nothing more to do for it." if job.enabled
            else _DONE if job.by_coder
            else "It is the user's own and it is off: they turn it on on the Jobs page."), shown="")
    from localm.audit import mode_writes
    if not mode_writes(job.session_mode):
        said = (f"Set up: {runs} The user sees a card; the job is saved only when they turn "
                "it on. " + _DONE)
    elif job.enabled:
        said = (f"Set up and turned on, as the user chose for such jobs: {runs} It runs at the next of these "
                "times, not now. " + _STARTED)
    else:
        said = (f"Set up and saved, switched off: {runs} The user sees a card and turns it on. "
                + _DONE)
    if not job.allow_shell:
        said += _FILES_ONLY
    if job.schedule_kind == "cron" and job.schedule.split()[2] in ("29", "30", "31"):
        said += " In a month without that day it does not run."
    left = schedules.not_needed(_session)
    if left:
        said += (f" Not needed any more: {', '.join(left)}. Delete what of it you wrote only "
                 "for the system's own scheduler.")
    return ToolResult.success(said, shown="")
