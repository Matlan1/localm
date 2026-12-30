# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the project's ``.localcoder/config.toml`` demands of every run: the tools that must
always ask, the turn limit and the sampling. The terminal, the page, jobs and MCP read it
here."""

from __future__ import annotations

import difflib
import math
from pathlib import Path
from typing import Any, NamedTuple

from .data_guard import near_path
from .project_config import (ProjectConfigUnreadable, find_project_config,
                             read_project_config_file)
from .turn_limit import validate_max_turns


class Demands(NamedTuple):
    """*always_confirm*: the tools that ask before every use. *values*: ``max_turns``,
    ``max_tokens``, ``temperature``, ``repeat_penalty`` and ``seed``, each only when the
    project sets it. *mistakes*: one sentence per setting that cannot be used as it is.
    *kept*: those of *always_confirm* that the settings no longer name (kept_asks.py)."""
    always_confirm: frozenset[str]
    values: dict[str, Any]
    mistakes: tuple[str, ...]
    kept: frozenset[str] = frozenset()

    def notes(self) -> list[str]:
        """What the user is told at the start of a session, without :func:`kept_note`."""
        names = [name for name in self.always_confirm - self.kept if _is_tool(name)]
        asks = [f"In this project the coder asks before each use of: {_names(names)}."] if names else []
        return [*asks, *self.mistakes]


def _whole(value) -> int:
    """*value* as a whole number; ``20.0`` and text of a number count too. Raises
    ValueError, TypeError or OverflowError for anything else."""
    number = value if isinstance(value, int) else float(value)
    if number != int(number):
        raise ValueError
    return int(number)


def _within(kind, low, high=math.inf):
    """A reader of a *kind* that is at least *low* and at most *high*."""
    def read(value):
        number = kind(value)
        if not low <= number <= high or number == math.inf:
            raise ValueError
        return number
    return read


_VALUES = {
    "max_turns": (validate_max_turns, "The project's max_turns is not used: it must be a whole "
                                      "number, 0 for no limit."),
    "max_tokens": (_within(_whole, 1), "The project's max_tokens is not used: it must be a whole "
                                    "number of 1 or more."),
    "temperature": (_within(float, 0, 2), "The project's temperature is not used: it must be a "
                                          "number from 0 to 2."),
    "repeat_penalty": (_within(float, 0.01), "The project's repeat_penalty is not used: it must "
                                             "be a number above 0."),
    "seed": (_whole, "The project's seed is not used: it must be a whole number."),
}


def _names(names) -> str:
    from .hooks import display_safe
    return ", ".join(display_safe(name) for name in sorted(names))


def _is_tool(name: str) -> bool:
    """Whether a tool has this *name*, or an MCP server or a plugin can have one."""
    from .tools.registry import TOOL_REGISTRY
    return name in TOOL_REGISTRY or name.startswith(("mcp_", "plugin_"))


def kept_note(names) -> str:
    """What the user is told about the *names* that went missing from always_confirm."""
    return (f"During a task these went missing from always_confirm: {_names(names)}. The coder "
            "still asks each time before these tools.")


def names_off_note(names) -> str:
    """What a question says about a change that takes *names* off always_confirm."""
    return f"With this the coder no longer asks each time before: {_names(names)}."


def code_tools() -> frozenset[str]:
    """Every tool that runs code of the project."""
    from .tools.registry import TOOL_REGISTRY
    return frozenset(name for name, tool in TOOL_REGISTRY.items() if tool.executes_project_code)


def with_code_tools(names) -> list[str]:
    """*names* with code_tools() in place of the entry that stands for them."""
    from .agent.constants import EXECUTES_PROJECT_CODE
    names = list(names)
    return names if EXECUTES_PROJECT_CODE not in names else [
        *(name for name in names if name != EXECUTES_PROJECT_CODE), *sorted(code_tools())]


def _name_list(asked) -> list[str] | None:
    names = [asked] if isinstance(asked, str) else asked
    return names if isinstance(names, list) and all(isinstance(n, str) for n in names) else None


def listed_tools(path: Path) -> tuple[str, ...]:
    """The tools the ``always_confirm`` of the settings file *path* names, in their order,
    none when it is no list of names. Raises ProjectConfigUnreadable."""
    return tools_named(read_project_config_file(path))


def tools_named(config: dict) -> tuple[str, ...]:
    """What :func:`listed_tools` returns, of settings that are read already."""
    from .agent.constants import EXECUTES_PROJECT_CODE
    names = _name_list(config.get("always_confirm", [])) or []
    return tuple(dict.fromkeys(n for n in names if n == EXECUTES_PROJECT_CODE or _is_tool(n)))


def project_demands(cwd: Path) -> Demands:
    """The demands of the project *cwd* belongs to. A value that cannot be used is left out
    and named in ``mistakes``; an ``always_confirm`` that is no list of names stands for
    code_tools(). What kept_asks.py keeps for the project is in force too. Raises
    ProjectConfigUnreadable."""
    from . import kept_asks
    from .tools.registry import TOOL_REGISTRY
    try:
        path = find_project_config(near_path(cwd))
        config = {} if path is None else read_project_config_file(path)
    except OSError as e:
        raise ProjectConfigUnreadable(str(e)) from e
    values: dict[str, Any] = {}
    mistakes: list[str] = []
    for key, (read, mistake) in _VALUES.items():
        value = config.get(key)
        if value is None:
            continue
        try:
            if isinstance(value, bool):
                raise ValueError
            values[key] = read(value)
        except (ValueError, TypeError, OverflowError):
            mistakes.append(mistake)
    asked = config.get("always_confirm", [])
    names = _name_list(asked)
    if names is None:
        names = sorted(code_tools())
        mistakes.append("The project's always_confirm must be a list of tool names. Until it is, "
                        "every tool that runs commands or tests asks.")
    names = with_code_tools(names)
    for name in names:
        if not _is_tool(name):
            near = difflib.get_close_matches(name, TOOL_REGISTRY, 1)
            mistakes.append(f"The project's always_confirm names {_names([name])}, but there is no "
                            "such tool." + (f" Did you mean {near[0]}?" if near else ""))
    kept = frozenset(with_code_tools(kept_asks.kept(cwd))) - frozenset(names)
    return Demands(frozenset(names) | kept, values, tuple(mistakes), kept)


def unreadable(error: Exception) -> str:
    """Why nothing starts in a project whose settings cannot be read."""
    return (f"Project config could not be read: {error}\nFix the file or remove it, then run "
            "again. It is not ignored, because it may set 'always_confirm' or 'mode' and "
            "starting without them would silently drop protections you configured.")
