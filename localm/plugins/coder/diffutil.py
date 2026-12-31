# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared diff computation for write_file/edit_file/patch_file tool calls.

The single place that reads a file's current content and branches by tool name
to work out what a call would change. Used by agent/execution.py's
``_patch_mode_intercept`` and ``_confirm_tool`` and by sessions.py's
``_diff_preview``.
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Iterable, Optional

from localm.pathsafe import is_unc_or_device_path

from localm import textfile

from .data_guard import far_share


_NO_NEWLINE_MARKER = "\\ No newline at end of file\n"


def unified_diff_lines(old: str, new: str, fromfile: str, tofile: str) -> list[str]:
    """``difflib.unified_diff`` of two texts with every line ending in a newline.

    A last line without a newline is followed by git's "No newline at end of
    file" marker line, so it can never run into the next diff line (``-last``
    then ``+first`` joined as ``-last+first``), and the diffs of several files
    still concatenate into one patch ``git apply`` accepts.
    """
    out: list[str] = []
    for line in difflib.unified_diff(
            textfile.lines(old, keepends=True), textfile.lines(new, keepends=True),
            fromfile=fromfile, tofile=tofile):
        out.append(line if line.endswith("\n") else line + "\n" + _NO_NEWLINE_MARKER)
    return out


def line_feeds(text: str) -> str:
    """*text* with every line ending written as a line feed, as the file tools
    read it, so a file with other line endings does not diff line by line."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def leading_diffs(diffs: Iterable[str], limit: int) -> tuple[str, int]:
    """The first of *diffs*, one per file, that together hold at most *limit*
    characters, joined, and how many they are. No further one is taken from
    *diffs* after the first that does not fit."""
    taken: list[str] = []
    size = 0
    for diff in diffs:
        size += len(diff)
        if size > limit:
            break
        taken.append(diff)
    return "".join(taken), len(taken)


def read_old_content_checked(cwd: Path, path_arg: str) -> tuple[str, bool]:
    """``(content, readable)`` for diff purposes.

    ``readable`` is False ONLY when the file EXISTS and could not be read (a
    lock, a permission denial), or when the path leads through a link to another
    computer the person did not say yes to, which is not looked at. A file that
    does not exist yet is ``("", True)``: a new file is a known, honest empty,
    not a failure.

    Use this at any CONSENT surface. ``read_old_content`` collapses the two into
    ``""``, and ``print_diff_preview``'s own contract reads ``""`` as "the file
    doesn't exist yet", so an overwrite of a file that merely failed to READ
    would render as a pure addition with nothing deleted. The ``is_file()``
    check below runs BEFORE the read, so a failure is known to be on an existing
    file.
    """
    if not path_arg:
        return "", True
    if far_share(cwd / path_arg, cwd) is not None:
        return "", False
    abs_path = (cwd / path_arg).resolve()
    if not abs_path.is_file():
        return "", True                    # a new file: an honest empty
    try:
        return textfile.read_text(abs_path), True
    except Exception:
        return "", False                   # EXISTS, and we could not read it


def read_old_content(cwd: Path, path_arg: str) -> str:
    """The file's current text content for diff purposes, or "" when it
    doesn't exist yet (a new file) or can't be decoded/read.

    Collapses those two cases for DISPLAY and patch-record paths. Do NOT use it
    where the result is shown to a user who is about to approve a write; see
    read_old_content_checked, which keeps them apart."""
    return read_old_content_checked(cwd, path_arg)[0]


def resolve_new_content(tool_name: str, args: dict, old_content: str) -> Optional[str]:
    """The new_content a write_file/edit_file/patch_file call would produce,
    given the file's old_content. For edit_file this is the tool's own resolution
    (``planned_edit_text``: an exact match first, else a single
    whitespace-tolerant one, re-indented when that keeps the file parsing),
    and *old_content* unchanged when the tool would refuse the call. For
    patch_file it is what the hunks make of *old_content*, whatever file the
    diff's own header names, and None when they do not apply. None for any other
    tool name."""
    if tool_name == "write_file":
        return args.get("content", "")
    if tool_name == "edit_file":
        from .tools.files import planned_edit_text
        planned = planned_edit_text(Path(str(args.get("path", ""))), old_content,
                                    str(args.get("old", "") or ""),
                                    str(args.get("new", "") or ""))
        return old_content if planned is None else planned
    if tool_name == "patch_file":
        from ._patch import PatchError, apply_diff
        try:
            return apply_diff(old_content, str(args.get("diff") or ""))
        except PatchError:
            return None
    return None


def compute_multifile_diff(cwd: Path, edits: object) -> Optional[str]:
    """
    Unified diff an ``edit_files`` call would produce, concatenated over every
    file it touches, or None when nothing would change OR when the batch would
    be REJECTED.

    The batch is planned by ``edit_files``' own planner (``plan_edit_files``),
    so the diff is what the tool writes: the same match rules (exact, else one
    whitespace-tolerant match), successive edits to one file composed, paths
    confined to *cwd*, and the whole batch rejected on any miss or syntax
    break. Unlike the single-file helpers this needs *cwd*, because the paths
    live inside the edit items.
    """
    from .tools.files import plan_edit_files
    plan = plan_edit_files(cwd, edits)
    if isinstance(plan, str):
        return None
    chunks = []
    for p in plan.targets:
        label = plan.labels[p]
        diff_lines = unified_diff_lines(
            plan.before[p], plan.after[p], f"a/{label}", f"b/{label}")
        if diff_lines:
            chunks.append("".join(diff_lines))
    return "".join(chunks) if chunks else None


def compute_search_replace_diff(cwd: Path, pattern: str, replacement: str,
                                glob_pattern: str = "**/*",
                                restricted: bool = False, allowed=None) -> Optional[str]:
    """
    Unified diff a ``search_replace`` call would produce, concatenated over
    every file it would touch, or None when nothing would change or the
    pattern is invalid.

    Unlike write_file/edit_file/edit_files, search_replace's target files are
    discovered at RUNTIME (a glob + regex sweep) rather than named in the call
    args, so there is no single old_content to diff against ahead of time. This
    calls the real tool with its own ``dry_run=True``, which is the SAME
    matching pass a real apply runs (see ToolResult.changes), rather than
    re-implementing the sweep here. *restricted* applies the same filter a
    restricted session's real apply does, so the diff never covers a file
    inside a ``.localcoder`` directory; *allowed* is the check of a scope, or None.
    """
    from .tools.files import tool_search_replace
    result = tool_search_replace(cwd, pattern, replacement, glob_pattern,
                                 dry_run=True, _restricted=restricted, _allowed=allowed)
    if not result.ok or not result.changes:
        return None
    chunks = []
    for rel, old_bytes, new_text in result.changes:
        # old_bytes are the raw bytes on disk, new_text has line feeds only.
        old_text = line_feeds(textfile.decode(old_bytes))
        diff_lines = unified_diff_lines(
            old_text, new_text, f"a/{rel}", f"b/{rel}")
        if diff_lines:
            chunks.append("".join(diff_lines))
    return "".join(chunks) if chunks else None


def planned_texts(cwd: Path, tool_name: str, args: dict, restricted: bool = False,
                  allowed=None) -> dict[Path, str]:
    """The new text of each file a file-writing call would change, by resolved path. Empty
    for a call that would change nothing or be refused, and for any other tool.
    *restricted* and *allowed* are those of :func:`compute_search_replace_diff`."""
    if tool_name == "edit_files":
        from .tools.files import plan_edit_files
        plan = plan_edit_files(cwd, args.get("edits"))
        return {} if isinstance(plan, str) else {Path(p).resolve(): plan.after[p] for p in plan.targets}
    if tool_name == "search_replace":
        from .tools.files import tool_search_replace
        result = tool_search_replace(cwd, str(args.get("pattern", "")), str(args.get("replacement", "")),
                                     str(args.get("glob") or "**/*"), dry_run=True,
                                     _restricted=restricted, _allowed=allowed)
        return {(cwd / rel).resolve(): text for rel, _, text in result.changes or ()} if result.ok else {}
    path = args.get("path")
    if not path or is_unc_or_device_path(str(path)):
        return {}
    old, readable = read_old_content_checked(cwd, str(path))
    new = resolve_new_content(tool_name, args, old) if readable else None
    return {} if new is None else {(cwd / str(path)).resolve(): new}


def compute_tool_diff(tool_name: str, args: dict, old_content: str) -> Optional[str]:
    """
    Unified diff a write_file/edit_file/patch_file tool call would produce
    against *old_content*, or None when nothing would change, a patch does not
    apply, or the tool isn't one of the three diff-producing writes.

    ``args["path"]`` is used only for the diff's a/ and b/ file labels.
    ``edit_files`` is not handled here - it spans several files, so it has no
    single *old_content*; use :func:`compute_multifile_diff` for it.
    """
    new_content = resolve_new_content(tool_name, args, old_content)
    if new_content is None:
        return None

    path_arg = args.get("path", "")
    diff_lines = unified_diff_lines(
        old_content, new_content, f"a/{path_arg}", f"b/{path_arg}")
    return "".join(diff_lines) if diff_lines else None
