# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command line that runs this interpreter's localm in a child process."""

import sys


def argv(*args: str, python: str = "", flags: tuple = ()) -> list:
    """``[python, "-P", *flags, "-m", "localm", *args]``; *python* defaults to ``sys.executable``.

    ``-P`` leaves the child's working directory off its import path, so the child imports the
    localm this interpreter has installed, also when it starts in a folder that holds another
    ``localm`` package (a checkout of localm)."""
    return [python or sys.executable, "-P", *flags, "-m", "localm", *args]
