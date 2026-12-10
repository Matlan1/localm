# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pieces of setup.bat that a test driver built from a slice of it needs."""

from __future__ import annotations

import re


def ask_routine(bat_text: str) -> str:
    """setup.bat's question reader, verbatim with the line ends of *bat_text*:
    ``:ask`` through ``:ask_halt`` and its closing ``()``. It calls ``:flush``,
    which the driver must also define."""
    m = re.search(r"(?m)^:ask\r?$", bat_text)
    assert m, "the :ask label moved or was renamed"
    end = re.search(r"(?m)^\(\)\r?$", bat_text[m.start():])
    assert end, ":ask_halt's closing () moved"
    return bat_text[m.start():m.start() + end.end()]
