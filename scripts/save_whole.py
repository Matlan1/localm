# SPDX-License-Identifier: AGPL-3.0-or-later
"""Saves a file of a developer script whole. Imports nothing of LocaLM."""
from __future__ import annotations

import os
import time
from pathlib import Path


def save_text(path: Path, text: str, *, encoding: str = "utf-8", newline: str | None = None) -> None:
    """Make the file at *path* hold *text*: all of it, or what it held before.

    *text* goes to a new file beside it, which then takes its place. The folder
    has to exist. A refused replace is tried again for a moment and then raised."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding=encoding, newline=newline)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)
