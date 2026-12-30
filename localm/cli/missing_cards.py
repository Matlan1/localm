# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the terminal says about chosen graphics cards that changed or are missing."""

from localm import discover, gpu_choice


def commands() -> str:
    """The commands that choose another card or all of them, for the setting the choice stands in; ""
    while one of the chosen cards is there."""
    from localm.config import load_config
    cfg = load_config()
    if not gpu_choice.missing(cfg)[1]:
        return ""
    key = "gpu_split_indices" if cfg.get("gpu_split_indices") else "main_gpu_index"
    return (f"Use another card: localm config {key} <number> (localm gpus lists them). "
            f'Use all cards: localm config {key} ""')


def lines() -> list:
    """``discover.gpu_choice_lines()``, each once, with :func:`commands` behind them."""
    said = discover.gpu_choice_lines()
    more = commands() if said else ""
    return [*said, more] if more else said
