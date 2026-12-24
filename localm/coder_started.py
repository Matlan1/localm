# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a localm command does when the coder started it and the user was not asked."""

from __future__ import annotations

import sys

import click


def _person_at_terminal() -> bool:
    """True when what this process prints and reads is a terminal window."""
    from localm.bugreport import stdin_is_interactive
    return stdin_is_interactive() and bool(sys.stdout and sys.stdout.isatty())


def stop_unasked_change(what: str = "LocaLM's keys or settings", **refusal_ends) -> None:
    """Call before a command changes *what*. Returns when the coder did not start
    this localm, or the user says yes here; else raises ClickException
    (``config.coder_command_refusal``, which takes *refusal_ends*). The question is
    asked only in a terminal window, such as one the coder opened for the user."""
    from localm.config import coder_command_refusal
    refusal = coder_command_refusal(what, **refusal_ends)
    if not refusal:
        return
    if _person_at_terminal():
        try:
            if click.confirm(f"The coder opened this window. Change {what}?"):
                return
        except click.Abort:
            pass
        raise click.ClickException("Not changed.")
    raise click.ClickException(refusal)
