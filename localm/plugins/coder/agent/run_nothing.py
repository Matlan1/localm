# SPDX-License-Identifier: AGPL-3.0-or-later
"""The switch "run nothing": the coder reads and changes files, but starts no command and no
test until the person turns it off.

While it is on, ``_execute_tool`` refuses every tool outside :data:`MAY_RUN`, so a tool
nobody has put on the list starts nothing. A tool added by an MCP server or a plugin asks
each time instead, since what it starts cannot be seen. What LocaLM would start by itself
asks :meth:`_RunNothingMixin.says_no`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

# The tools that start no program the model or the project chose. ``schedule_job`` is
# refused with programs, the git tools when the project names a program for git.
MAY_RUN: frozenset[str] = frozenset({
    "read_file", "write_file", "edit_file", "edit_files", "patch_file", "edit_notebook_cell", "search_replace",
    "list_dir", "tree", "grep", "search_files", "find_references", "outline_file", "read_env", "read_output",
    "git_status", "git_diff", "git_log", "git_commit", "git_push", "git_create_branch",
    "check_shell_job", "kill_shell_job", "check_agent_job",
    "spawn_agent", "spawn_agent_background", "dispatch_parallel",
    "fetch_url", "web_search", "generate_image", "rag_list_collections", "rag_search",
    "browser_navigate", "browser_read", "browser_click", "browser_fill", "browser_screenshot",
    "browser_console", "browser_network", "browser_close",
    "set_todos", "read_todos", "list_skills", "use_skill", "search_tools", "schedule_job",
    "ask_user", "enter_plan_mode", "exit_plan_mode",
})

NOTE_ON = ("[run nothing] The user has switched running off. Read and change files as the task needs, but "
           "start no command, no program and no test: such calls are refused. In your answer name what "
           "should be run, and claim no result of it.")
NOTE_OFF = "[run nothing is off] The user allows commands and tests again."


def goal_refusal(command) -> str:
    """What the person reads when a task with the goal *command* does not start."""
    from ..verify import command_text
    return f'The goal needs `{command_text(command)}`, and "run nothing" is on. Turn it off or leave out the goal.'


def refusal(name: str, args: dict, tool_def: Any, cwd: Path, can_ask: bool) -> Optional[str]:
    """What the model reads when tool *name* may not run with *args* while the switch is on,
    or None when it may. An added tool may where somebody can be asked (*can_ask*)."""
    added = getattr(tool_def, "untrusted_docs", False) is True
    if tool_def is None or added and can_ask:
        return None
    why = "it starts a program"
    if name in MAY_RUN and not added:
        if name.startswith("git_") or name in ("dispatch_parallel", "spawn_agent_background"):
            from ..tools.git import git_programs
            if not git_programs(cwd, str(args.get("remote") or "origin") if name == "git_push" else None):
                return None
            why = "the project names a program that git would start"
        elif name != "schedule_job" or not args.get("programs"):
            return None
        else:
            why = "the job may run programs; one that only works on files can be set up"
    return (f"'{name}' was not run: the user has switched running off, and {why}. Do not call it again. Go on "
            "with what can be done without it, and name in your answer what should be run.")


class _RunNothingMixin:
    """The state of the switch on the Agent."""

    if TYPE_CHECKING:
        cwd: Path
        _no_run_order: Any

        def _emit(self, event_type: str, **data) -> None: ...

    _run_nothing: bool = False
    _run_nothing_ended: bool = False      # turned off since the last message of the person
    _hooks_left_out: bool = False         # said in this task that hooks after a change do not run

    @property
    def run_nothing(self) -> bool:
        """Whether the switch is on for this agent or any ancestor."""
        parent = getattr(self, "parent", None)
        return self._run_nothing is True or getattr(parent, "run_nothing", False) is True

    def set_run_nothing(self, on: bool) -> None:
        """Turn the switch of this agent on or off."""
        self._run_nothing_ended = self._run_nothing and not on
        self._run_nothing = bool(on)
        self._emit("run_nothing", on=bool(on))

    def _run_nothing_note(self) -> str:
        """What the model is told about the switch with the next message, or ""."""
        ended, self._run_nothing_ended = self._run_nothing_ended, False
        return NOTE_ON if self.run_nothing else NOTE_OFF if ended else ""

    def says_no(self) -> str:
        """The reason (``run_end.Said``) why LocaLM starts nothing by itself: the switch, else the
        order in the person's request; "" when it may."""
        from ..run_end import reason
        if self.run_nothing:
            return reason("nothing")
        return reason("order", self._no_run_order.words) if self._no_run_order else ""
