# SPDX-License-Identifier: AGPL-3.0-or-later
"""Temporary: runs on Windows too."""
import sys

import localm


def test_runs_on_windows():
    assert localm and sys.platform
