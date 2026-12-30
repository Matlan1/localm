# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the model of the ``start_model`` setting can load at a start, and the English
words for why not. Asked by every start that names no model, the start menu, the
double-click chat of localm.bat and the settings page."""

from __future__ import annotations

import sys

# start_problem() -> the words behind the model's name on the console and in the start menu.
PROBLEM_WORDS = {"removed": "no longer in LocaLM", "file": "file not found", "kind": "cannot chat"}
# Said by a start that loads no model because none was chosen.
NONE_SET = "No model is set to load at start."


def chosen(config: dict) -> str:
    """The model *config* has a start that names none load: the one ``start_model`` names,
    for START_WITH_LAST the ``last_model`` kept, and "" for none."""
    from localm.model_ids import START_WITH_LAST, START_WITHOUT_MODEL
    wanted = config.get("start_model") or START_WITHOUT_MODEL
    if wanted == START_WITH_LAST:
        wanted = config.get("last_model") or START_WITHOUT_MODEL
    return "" if wanted == START_WITHOUT_MODEL else str(wanted)


def note_loaded(name: str) -> None:
    """Keep *name*, a model that was just loaded and is the one in use, as ``last_model``
    while ``start_model`` is START_WITH_LAST. Nothing is written for any other setting,
    for a name that is not registered, and for a model that is not one to chat with.
    Blocking; a failure is logged as a warning."""
    from localm.config import load_config, load_registry, update_config
    from localm.model_ids import START_WITH_LAST

    from .registry import chat_load_refusal, is_transcription_model
    try:
        config = load_config()
        if config.get("start_model") != START_WITH_LAST or config.get("last_model") == name:
            return
        registry = load_registry()
        if (name in registry and chat_load_refusal(name, registry) is None
                and not is_transcription_model(name, registry[name])):
            update_config(lambda c: c.update(last_model=name))
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("the model loaded last could not be kept for the next start: %s", e)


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
    """Print the model the double-click chat starts: the one set to load at the start.
    When none is set or the set one cannot load, print ":no-chat" and say why on stderr;
    with none set and no chat model registered, print nothing."""
    from localm.config import load_config, load_registry

    from .registry import is_llm
    registry = load_registry()
    wanted = chosen(load_config())
    if not wanted:
        if not any(is_llm(entry) for entry in registry.values()):
            return
        why = NONE_SET
    else:
        problem = start_problem(wanted, registry)
        why = set_at_start(wanted, problem) if problem else ""
    if why:
        print(why, "No chat was started.", file=sys.stderr)
    print(":no-chat" if why else wanted)
