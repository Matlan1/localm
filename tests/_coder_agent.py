# SPDX-License-Identifier: AGPL-3.0-or-later
"""For tests that put a stand-in in the place of ``localm.plugins.coder.agent.Agent``."""

import importlib

# The modules that take the class into their own names when they are first imported.
HOLDERS = ("runner", "cli.estimate", "cli.goal", "cli.repl")


def hold_the_real_agent() -> None:
    """Import every module that keeps ``Agent``, so that none of them is first imported while a stand-in is there and
    keeps it for the tests that follow in the same process. Call it right before the replacement."""
    for name in HOLDERS:
        importlib.import_module(f"localm.plugins.coder.{name}")
