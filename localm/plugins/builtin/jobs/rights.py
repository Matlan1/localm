# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a job of the coder may do now, for the Jobs page, the coder's conversation and the terminal."""

from __future__ import annotations

from pathlib import Path

from localm.debuglog import logger

from .runner import shell_authorized
from .store import Job, cwd_unc_error


def rights(job: Job) -> dict:
    """``programs``: whether *job*, a job of the coder, may start programs when it runs (it was
    given the right, and the key it belongs to still has it). ``asks``: LocaLM's own tools for
    programs before which its project asks and which it therefore cannot use; all of them
    when the project's settings cannot be read. Changes nothing."""
    from localm.plugins.coder.data_guard import project_path
    from localm.plugins.coder.demands import project_demands
    from localm.plugins.coder.project_config import ProjectConfigUnreadable
    from localm.plugins.coder.tools.registry import TOOL_REGISTRY
    if not job.allow_shell or not shell_authorized(job)[0]:
        return {"programs": False, "asks": []}
    own = {name: tool for name, tool in TOOL_REGISTRY.items() if not name.startswith(("mcp_", "plugin_"))}
    asks = {name for name, tool in own.items() if tool.executes_project_code}
    try:
        if not cwd_unc_error(job.cwd):
            listed = project_demands(project_path(Path(job.cwd or ".").expanduser())).always_confirm
            if "run_shell" not in listed or not _changes_files_unasked(own, listed):
                asks &= listed
            else:
                asks -= {"run_shell_background"} - listed
    except (ProjectConfigUnreadable, OSError, RuntimeError, ValueError) as e:
        logger.debug("jobs: the project settings of job %s could not be read: %r", job.id, e)
    return {"programs": True, "asks": sorted(asks)}


def _changes_files_unasked(own: dict, listed) -> bool:
    """Whether a run without questions changes files although *listed* tools ask. The coder then
    asks before every tool that runs code of the project when run_shell asks
    (``_hook_run_gate``)."""
    return any(tool.destructive and not tool.executes_project_code and not name.startswith("git_")
               and not tool.confirm_always and name not in listed for name, tool in own.items())


def rights_text(may: dict) -> str:
    """:func:`rights`'s answer as a sentence for the terminal."""
    if not may["programs"]:
        return "Only reads and changes files in its folder."
    if not may["asks"]:
        return "Can run programs."
    return (f"Can run programs, but not {', '.join(may['asks'])}: this project asks first, "
            "and in a job nobody answers.")
