# SPDX-License-Identifier: AGPL-3.0-or-later
"""The schedule_job tool: set up a scheduled job that waits for the user."""

from __future__ import annotations

from pathlib import Path

from .base import ToolResult

_DONE = ("Nothing more to do for it, no script and no trial run. Tell the user that it waits here in the "
         "conversation until they turn it on, not in the system's scheduler; do not say that it is running or active.")
_STARTED = ("Nothing more to do for it, no script and no trial run. Tell the user that it is on and when "
            "it runs.")
_WHICH = ("Not set up yet: 'programs' is missing. Call this again with 'programs' alone, the rest stays as you gave "
          "it. false: each run lists, reads, checks and writes files with its own tools, which is no program. "
          "true: the task cannot be done without starting something, like tests or a build.")
_ASKS = {
    "starts": ("Not set up yet: the task reads as if its runs start something, and with 'programs' false they cannot. "
               "Call this again with 'programs' alone, true or false."),
    "words": ("Not set up yet, one change and it is: each run is a coder that lists, reads and writes files with its own "
              "tools, and the user seems to ask for no program. Call this again with 'programs' false and 'task' as the user "
              "said it, without a script or a command. Only if that cannot do it, call it with 'programs' true."),
}
_TIMES = ("Not set up yet: you first gave the time as '{}' and now as '{}'. Call this again with 'when' alone, as the "
          "user asked for it.")
_FILES_ONLY = (" Its runs can read and change files but start nothing: no tests, no script, no "
               "command. If the task needs one, call this again now with 'programs' true; that "
               "takes the place of this job.")
_NOTHING_TO_START = (" Set up with 'programs' false: its runs list, read and change files with their own tools, and the "
                     "task names nothing to start. Only if it does, give this whole call again with 'programs' true.")


def tool_schedule_job(cwd: Path, name=None, task=None, when=None, programs=None,
                      _session=None) -> ToolResult:
    """Set up a job for the session's folder (schedules.Schedules.propose). It is off
    until the user turns it on."""
    from ..schedules import Refused, first_run, when_text
    from ..schedules import when as when_of
    schedules = getattr(_session, "schedules", None)
    if schedules is None:
        return ToolResult.error("schedule_job is not available in this session.")
    if isinstance(programs, str) and programs.strip().lower() in ("true", "false"):
        programs = programs.strip().lower() == "true"
    call, taken, times = schedules.fill({"name": name, "task": task, "when": when, "programs": programs})
    if times:
        return ToolResult.error(_TIMES.format(*times))
    call["programs"], note = schedules.rights(call["task"], call["programs"])
    if call["programs"] is None:
        return ToolResult.error(_ASKS.get(note, _WHICH))
    try:
        job, new = schedules.propose(_session, call["name"], call["task"], call["when"], programs=call["programs"])
    except Refused as e:
        return ToolResult.error(str(e))
    schedules.asked = None
    runs = when_text(when_of(job))
    if not new:
        return ToolResult.success(f"This job is set up already ({runs[:-1]}). " + (
            "It is on. Nothing more to do for it." if job.enabled
            else _DONE if job.by_coder
            else "It is the user's own and it is off: they turn it on on the Jobs page."), shown="")
    from localm.audit import mode_writes
    if not mode_writes(job.session_mode):
        said = (f"Set up: {runs} The user sees it here; the job is saved only when they turn "
                "it on. " + _DONE)
    elif job.enabled:
        said = (f"Set up and turned on, as the user chose for such jobs: {runs} First run: {first_run(job)}, not "
                "now. " + _STARTED)
    else:
        said = (f"Set up and saved, switched off: {runs} The user sees it here and turns it on. "
                + _DONE)
    if taken:
        said += f" Taken from your call before: {', '.join(taken)}."
    if not job.allow_shell:
        said += _NOTHING_TO_START if note else _FILES_ONLY
    if job.schedule_kind == "cron" and job.schedule.split()[2] in ("29", "30", "31"):
        said += " In a month without that day it does not run."
    left = schedules.not_needed(_session)
    if left:
        said += (f" Not needed any more: {', '.join(left)}. Delete what of it you wrote only "
                 "for the system's own scheduler.")
    return ToolResult.success(said, shown="")
