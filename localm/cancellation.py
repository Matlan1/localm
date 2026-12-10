# SPDX-License-Identifier: AGPL-3.0-or-later
"""The base of the exceptions that end work a user cancelled."""

from __future__ import annotations


class Cancelled(Exception):
    """Ends work the user cancelled. Code that catches ``Exception`` around a
    call that may raise it re-raises it unchanged, so a cancel is never
    reported as a failure of that call."""
