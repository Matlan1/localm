# SPDX-License-Identifier: AGPL-3.0-or-later
"""The question of ``localm pull`` before a download that the person's own ComfyUI would not
find: where the file goes. The page asks the same in ``chooseComfyPlace`` (app/helpers.js)."""

from __future__ import annotations

import sys

import localm.model_manager as _mm  # read package-patchable names at call time
from localm.media import comfy_own

from ._shared import _gui_job, console
from ._transfer import format_size

#: Every sentence of the question. {size} stands with a blank before it, "" when it is not known.
TEXTS = {
    "title": "Where should {name} go?",
    "body": "Your ComfyUI would not find this file{size} in LocaLM's folder.",
    "link": ("Add the link", "It goes to {ours}. Your ComfyUI finds it from its next start with custom nodes on. "
                             "This also counts for later downloads."),
    "comfyui": ("Save into ComfyUI", "It goes to {theirs}. This also counts for later downloads."),
    "localm": ("Download anyway", "It goes to {ours}, and your ComfyUI does not find it."),
    "cancel": ("Cancel", "Nothing is downloaded."),
}
#: Those that differ when LocaLM's folder holds the file already.
TEXTS_THERE = {
    "title": "{name} is already downloaded",
    "body": "It is in LocaLM's folder, and your ComfyUI does not find it there.",
    "link": ("Add the link", "Without a new download: your ComfyUI finds it from its next start with custom nodes "
                             "on. This also counts for later downloads."),
    "comfyui": ("Save into ComfyUI", "It is downloaded again{size}, to {theirs}. This also counts for later "
                                     "downloads."),
    "cancel": ("Cancel", "The file stays as it is."),
}


def person_at_terminal() -> bool:
    """Whether a person can read a question of this process and answer it."""
    return _mm.can_prompt() and sys.stdout.isatty() and not _gui_job()


def ask_place(name: str, size: int | None, folder: str, again: bool) -> bool:
    """Ask the person at the terminal what :func:`comfy_own.place_question` finds for a CivitAI
    download, *again* as there, and save the choice of a link or of their ComfyUI. False when
    the pull is to end: cancelled, or the choice could not be saved, which is said. True also
    without a question, when there is none or nobody to ask, and for a file that is there and
    stays as it is."""
    import click
    from rich.markup import escape
    question = (comfy_own.place_question(folder, name, size, comfy_own.CIVITAI_PLUGIN, again)
                if person_at_terminal() else None)
    if question is None:
        return True
    texts = {**TEXTS, **(TEXTS_THERE if question.exists else {})}
    known = {"name": name, "size": f" ({format_size(size)})" if size else "",
             "ours": question.ours, "theirs": question.theirs}
    ways = [*question.ways, "cancel"]
    console.print(f"[bold]{escape(str(texts['title']).format(**known))}[/bold]\n"
                  f"{escape(str(texts['body']).format(**known))}")
    for number, way in enumerate(ways, 1):
        label, what = texts[way]
        console.print(f"  {number}. [bold]{label}[/bold]: {escape(what.format(**known))}")
    way = ways[click.prompt("Your choice", type=click.IntRange(1, len(ways))) - 1]
    if way == "cancel":
        console.print("Cancelled. " + ("The file stays as it is." if question.exists else "Nothing was downloaded."))
        return question.exists
    if way == comfy_own.KEEP:
        return True
    refusal, said = comfy_own.save_choice(way)
    for line in [refusal, "Nothing was downloaded."] if refusal else said:
        console.print(f"[yellow]{escape(line)}[/yellow]")
    return not refusal
