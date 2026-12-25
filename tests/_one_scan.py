# SPDX-License-Identifier: AGPL-3.0-or-later
"""Several checks of one expensive scan in a single test."""

from __future__ import annotations

from typing import Callable

import pytest


def run_checks(*checks: Callable[[], None]) -> None:
    """Call every check, also after one of them failed, then fail once with the
    name and the message of each failed check."""
    failed: list[str] = []
    for check in checks:
        try:
            check()
        except Exception as e:
            failed.append(f"{check.__name__}: {type(e).__name__}: {e}")
    if failed:
        pytest.fail("\n\n".join(failed), pytrace=False)
