# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the model of the ``start_model`` setting can load at a start, and the English
words for why not. Asked by every start that names no model, the start menu, the
double-click chat of localm.bat and the settings page."""

from __future__ import annotations

import sys

# start_problem() -> the words behind the model's name on the console and in the start menu.
PROBLEM_WORDS = {"removed": "no longer in LocaLM", "file": "file not found", "kind": "cannot chat"}


def start_problem(name: str, registry: dict) -> str:
    """Why a start cannot load the model *name*: "removed" (not in *registry*), "file" (its
    file is not there or cannot be looked at) or "kind" (chat cannot load it), or "" when it
    can. Reads the file system."""
    from .registry import chat_load_refusal, get_model_info
    if name not in registry:
        return "removed"
    try:
        found = get_model_info(name, reg=registry)
    except OSError:
        found = None
    if found is None:
        return "file"
    return "" if chat_load_refusal(name, registry) is None else "kind"


def set_at_start(name: str, problem: str) -> str:
    """The sentence naming the set start model *name* with its *problem*."""
    return f"{name} ({PROBLEM_WORDS[problem]}) is set to load at start."


def print_double_click_model() -> None:
    """Print the model the double-click chat starts: the one set to load at the start, else
    the first chat model by name when none was ever chosen; nothing when there is none. For
    a set model that cannot load and for a start without a model, print ":no-chat" and say
    why on stderr."""
    from localm.config import load_config, load_registry
    from localm.model_ids import START_WITHOUT_MODEL

    from .registry import is_llm
    registry = load_registry()
    wanted = load_config().get("start_model") or ""
    if wanted:
        if wanted == START_WITHOUT_MODEL:
            why = "No model is set to load at start."
        else:
            problem = start_problem(wanted, registry)
            why = set_at_start(wanted, problem) if problem else ""
        if why:
            print(why, "No chat was started.", file=sys.stderr)
        print(":no-chat" if why else wanted)
        return
    print(next((n for n in sorted(registry) if is_llm(registry[n])), ""))
