# SPDX-License-Identifier: AGPL-3.0-or-later
"""The sentences ``localm rm`` and the MCP tool say about a removal."""

from __future__ import annotations

from rich.markup import escape

from . import removal
from ._shared import console


def size_text(n: int) -> str:
    for unit, step in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if n >= step:
            return f"{n / step:.1f} {unit}"
    return f"{n} bytes"


def why_not_deleted(m: removal.ModelPlan) -> str:
    """Why the files of *m* stay when files are deleted; "" when they go."""
    if m.outcome == removal.SHARED:
        return "its files stay, still used by " + ", ".join(m.used_by)
    if m.outcome == removal.OUTSIDE:
        return f"its files stay, they are outside localm's folder: {m.path}"
    if m.outcome == removal.LINKED:
        return (f"its files stay, the models folder is a link and the setting "
                f"{removal.LINKED_KEY} keeps localm from deleting them: {m.path}")
    if m.outcome == removal.MISSING:
        return "its files are already missing"
    if m.outcome == removal.CORRUPT:
        return "its entry is damaged and names no file"
    return ""


def plan_lines(plan: removal.RemovalPlan, delete_files: bool) -> list[str]:
    """What the removal does, one line per model and file."""
    out = []
    for m in plan.models:
        stays = why_not_deleted(m)
        if stays or not delete_files:
            where = f" ({m.path})" if not stays and m.path is not None else ""
            out.append(f"{m.name}: leaves the list; {stays or 'its files stay' + where}")
        else:
            out.append(f"{m.name}: leaves the list and its files are deleted "
                       f"({size_text(m.size)})")
            out += [f"  {f.path}" for f in m.files]
            if any(not f.frees for f in m.files):
                out.append("  a file has a second name elsewhere on the drive (a hard link), so "
                           "deleting it frees no space")
            if m.unknown:
                out.append("  stays, not known as a file of this model: " + ", ".join(m.unknown))
        if m.projector_used_by and delete_files and not stays:
            out.append(f"  its vision projector stays, {', '.join(m.projector_used_by)} uses it"
                       + (f": {m.projector}" if m.projector is not None else ""))
        if m.projector_of and delete_files and not stays:
            out.append("  it is the vision projector of " + ", ".join(m.projector_of))
    for proj in _going_projectors(plan, delete_files):
        out.append(f"with its vision projector: {proj}")
    return out


def _going_projectors(plan: removal.RemovalPlan, delete_files: bool) -> list:
    return [p for p in plan.projectors
            if delete_files or all(m.outcome == removal.OUTSIDE for m in plan.models
                                   if m.projector == p)]


def result_lines(done: removal.Removed, delete_files: bool) -> list[str]:
    out = [f"Deleted {p}" for p in done.deleted]
    kept = dict(done.kept)
    for name in done.names:
        if name in kept:
            out.append(f"Removed {name} from the list. Its files stay: {kept[name]}"
                       + (f" (still used by {', '.join(done.used_by[name])})"
                          if name in done.used_by else "")
                       + (f" (kept under the name {done.renamed[name]})" if name in done.renamed else ""))
        else:
            out.append(f"Removed {name}")
    if done.kept and not delete_files:
        out.append('To list one again: localm add "<path>". To delete files too: '
                   "localm rm NAME --delete-files")
    out += [f"Not removed: {name}. {why}" for name, why in done.failed]
    return out


def print_result(done: removal.Removed, delete_files: bool) -> None:
    kept = dict(done.kept)
    for p in done.deleted:
        console.print(f"[dim]Deleted {escape(str(p))}[/dim]")
    for name in done.names:
        if name in kept:
            console.print(f"[green]✓[/green] Removed [bold]{escape(name)}[/bold] from the list. "
                          f"[dim]Its files stay: {escape(str(kept[name]))}[/dim]")
            if name in done.used_by:
                console.print(f"  Still used by {escape(', '.join(done.used_by[name]))}.")
            if name in done.renamed:
                console.print(f"  It is kept under the name [bold]{escape(done.renamed[name])}[/bold], "
                              f"another kept model is named {escape(name)}.")
        else:
            console.print(f"[green]✓[/green] Removed [bold]{escape(name)}[/bold]")
    if done.freed:
        console.print(f"[dim]{size_text(done.freed)} freed.[/dim]")
    for name, why in done.failed:
        console.print(f"[red]Not removed: {escape(name)}.[/red] {escape(why)}")
