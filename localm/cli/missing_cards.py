# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the terminal says about chosen graphics cards that changed or are missing."""

from localm import discover


def commands() -> str:
    """The commands that choose another card or all of them, for the settings the choice stands in; ""
    while one of the chosen cards is there and told from the others."""
    from localm.config import load_config
    if not (discover.missing_cards() or discover.unclear_cards()):
        return ""
    cfg = load_config()
    keys = [k for k in ("gpu_split_indices", "main_gpu_index") if cfg.get(k) not in (None, [])]
    return (f"LocaLM uses another card only if you choose it. Use another card: localm config {keys[0]} <number> (localm gpus lists them). "
            "Use all cards: " + " and ".join(f'localm config {k} ""' for k in keys))


def lines() -> list:
    """``discover.gpu_choice_lines()``, each once, with :func:`commands` behind them."""
    said = discover.gpu_choice_lines()
    more = commands() if said else ""
    return [*said, more] if more else said
