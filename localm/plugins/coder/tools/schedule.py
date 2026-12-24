# SPDX-License-Identifier: AGPL-3.0-or-later
"""The schedule_job tool: set up a scheduled job that waits for the user."""

from __future__ import annotations

from pathlib import Path

from .base import ToolResult

_NOT_ON = "Do not say that it is running or active."


def tool_schedule_job(cwd: Path, name=None, task=None, at=None, days=None,
                      day_of_month=None, every_minutes=None, programs=False,
                      _session=None) -> ToolResult:
    """Set up a job for the session's folder (schedules.Schedules.propose). It is off
    until the user turns it on."""
    from ..schedules import Refused
    schedules = getattr(_session, "schedules", None)
    if schedules is None:
        return ToolResult.error("schedule_job is not available in this session.")
    if isinstance(programs, str) and programs.strip().lower() in ("true", "false"):
        programs = programs.strip().lower() == "true"
    try:
        job, new = schedules.propose(
            _session, name, task, programs=programs if programs is not None else False,
            at=at, days=days, day_of_month=day_of_month, every_minutes=every_minutes)
    except Refused as e:
        return ToolResult.error(str(e))
    if not new:
        return ToolResult.success(
            "There is a job with this task, folder and time already. It is "
            f"{'on' if job.enabled else 'off'}.")
    if job.session_mode == "privacy":
        said = ("The user sees a card. The job is saved only when they turn it on. "
                + _NOT_ON)
    else:
        said = f"Saved, switched off. The user sees a card and turns it on. {_NOT_ON}"
    if job.schedule_kind == "cron" and job.schedule.split()[2] in ("29", "30", "31"):
        said += " In a month without that day it does not run."
    return ToolResult.success(said)
