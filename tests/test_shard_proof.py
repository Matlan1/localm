# SPDX-License-Identifier: AGPL-3.0-or-later
"""Temporary: fails on Windows only."""
import sys

import localm


def test_fails_on_windows():
    assert localm and sys.platform != "win32"
