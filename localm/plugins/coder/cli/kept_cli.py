# SPDX-License-Identifier: AGPL-3.0-or-later
"""The terminal's line about tools that went missing from a project's ``always_confirm``."""

from __future__ import annotations

import sys


def say_kept_asks(agent, ask: bool = True, to_stderr: bool = False) -> None:
    """Say which tools *agent* keeps asking about (``Agent.kept_asks``), if any. With *ask*
    and a terminal on both sides, take the answer: put them back, stop asking, or leave it."""
    from ..demands import kept_note
    from ..display import print_error, print_info
    from ..kept_asks import TrustStoreUnreadable
    from ..project_config import ProjectConfigUnreadable
    from .job_prompt import terminal_answers
    if not agent.kept_asks or agent.restricted:
        return
    shown = agent.kept_asks
    print_info(kept_note(shown), to_stderr=to_stderr)
    if not (ask and terminal_answers()):
        return
    try:
        answer = input("  p = put them back, s = stop asking each time, Enter = leave it: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if answer in ("p", "s"):
        try:
            agent.settle_kept_asks(answer == "p", shown)
        except (OSError, ValueError, TrustStoreUnreadable, ProjectConfigUnreadable) as e:
            print_error(str(e))
