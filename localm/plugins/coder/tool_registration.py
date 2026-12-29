# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared TOOL_REGISTRY insertion helper for the two foreign-tool adapters:
mcp.py's ``register_mcp_tools`` (subprocess JSON-RPC servers) and
plugin_tools.py's ``register_plugin_tools`` (in-process plugin-exported
functions). The two adapters need different transports and stay separate; only
the namespacing, collision handling, description neutralisation and insertion
steps are shared here.
"""

from __future__ import annotations

from typing import Callable, Optional

from .provenance import neutralise
from .tools import TOOL_REGISTRY, ToolDef


def register_foreign_tool(
    reg_name: str,
    *,
    fn,
    description: str,
    params: dict,
    destructive: bool,
    source_label: str,
    registered: list,
    warnings: list,
    reuse_if_already_ours: Optional[Callable[[ToolDef], bool]] = None,
    executes_project_code: bool = False,
    confirm_always: bool = False,
    trusted: bool = False,
) -> None:
    """
    Insert one foreign (MCP or plugin) tool into TOOL_REGISTRY under
    *reg_name*, appending to *registered*/*warnings* in place.

    A name clash with an unrelated entry warns and skips. When
    *reuse_if_already_ours* is given and returns True for the existing entry,
    the clash is a harmless re-registration (a plugin re-running the same
    discovery, or a later run reusing a pooled MCP server) and *reg_name* is
    silently reused instead of warned about.

    *description* is neutralised (defangs any chat-template control token /
    frame marker a foreign name/description could carry into the system
    prompt - the model's highest-trust context) before insertion, and the
    entry is flagged ``untrusted_docs=True`` so prompts.py records its
    catalogue block as an untrusted range of the system prompt.

    *executes_project_code*, *confirm_always* and *trusted* set the ToolDef flags of
    the same names.
    """
    if reg_name in TOOL_REGISTRY:
        if reuse_if_already_ours is not None and reuse_if_already_ours(TOOL_REGISTRY[reg_name]):
            registered.append(reg_name)
        else:
            warnings.append(f"{source_label} tool name clash, skipped: {reg_name}")
        return

    TOOL_REGISTRY[reg_name] = ToolDef(
        name=reg_name,
        fn=fn,
        description=neutralise(description.strip()),
        params=params,
        destructive=destructive,
        untrusted_docs=True,
        executes_project_code=executes_project_code,
        confirm_always=confirm_always,
        trusted=trusted,
    )
    registered.append(reg_name)
