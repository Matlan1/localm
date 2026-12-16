# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turns the worker's WARN/ERROR log lines into the lines a job log shows.

stable-diffusion.cpp logs the failures it recovers from at WARN/ERROR level
before it recovers: a VAE decode or encode that does not fit in VRAM logs a
failed graph allocation and a failed compute, then logs that it retries with
tiling, and the job goes on. ``RecoveredWarnings`` holds such a sequence back
and, when the retry line arrives, replaces it with one plain line. A
generation that runs out of memory within its VRAM budget logs the failed
allocation and compute; ``budget_retry`` drops that sequence when the backend
retries without the budget. Lines that are not followed by a
recovery are shown unchanged by ``flush``, so a real failure is never hidden.
Every raw line goes to the debug log whether or not it is collapsed.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

_PRECURSORS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bgraph allocation failed\b",
    r"\bsegment \d+/\d+ \([^)]*\) failed during\b",
    r"\bcompute failed: ",
    r"\bvae (?:en|de)code compute failed",
    r"\breducing vae (?:decode )?tiles from",
))
_TILE_FAILED = re.compile(r"vae (?:en|de)code compute failed while processing a tile",
                          re.IGNORECASE)
_ENCODE_FAILED = re.compile(r"\bvae encode compute failed", re.IGNORECASE)
_VAE_RETRY = re.compile(
    r"vae (?:decode )?ran out of memory; retrying with (spatial\+temporal|spatial|temporal) tiling",
    re.IGNORECASE)
_NO_PROJECTION = re.compile(r"no latent to rgb projection known", re.IGNORECASE)

NO_PREVIEW = "No live preview is available for this model."

_RETRY_WORDS = {
    "spatial": "tiles",
    "temporal": "time slices",
    "spatial+temporal": "tiles and time slices",
}


def vae_retry_message(mode: str, smaller: bool, encode: bool = False) -> str:
    """The job-log line for a VAE decode (or, with *encode*, encode) retry in
    *mode* (``spatial``, ``temporal`` or ``spatial+temporal``); *smaller* when
    the pass was already tiled and the tiles are being reduced."""
    words = _RETRY_WORDS.get(mode.lower(), "tiles")
    verb, ing = ("encode", "encoding") if encode else ("decode", "decoding")
    if smaller:
        return f"Still not enough VRAM; {ing} in smaller {words}."
    return f"Not enough VRAM to {verb} in one piece; {ing} in {words}."


def vae_escalation_message(mode: str, encode: bool = False) -> str:
    """The job-log line for a second decode (or encode) retry that changes *mode*."""
    ing = "encoding" if encode else "decoding"
    return f"Still not enough VRAM; {ing} in {_RETRY_WORDS.get(mode.lower(), 'tiles')}."


class RecoveredWarnings:
    """Relays worker log lines to *say*, collapsing recovered sequences. Once
    *cancelled* returns True the worker's failure lines are the cancel itself:
    they go to the debug log only."""

    def __init__(self, say: Callable[[str], None],
                 cancelled: Optional[Callable[[], bool]] = None) -> None:
        self._say = say
        self._cancelled = cancelled
        self._pending: list[str] = []
        self._no_preview_said = False
        self._retry_mode: Optional[str] = None

    def _is_cancelled(self) -> bool:
        try:
            return bool(self._cancelled is not None and self._cancelled())
        except Exception:
            return False

    def _raw(self, text: str) -> None:
        self._say(f"stable-diffusion.cpp: {text}")

    def line(self, text: str) -> None:
        """Handle one WARN/ERROR line from the worker."""
        from localm.debuglog import logger
        logger.debug("sd.cpp: %s", text)
        if self._is_cancelled():
            self._pending.clear()
            return
        retry = _VAE_RETRY.search(text)
        if retry:
            smaller = any(_TILE_FAILED.search(p) for p in self._pending)
            encode = any(_ENCODE_FAILED.search(p) for p in self._pending)
            self._pending.clear()
            mode = retry.group(1).lower()
            if self._retry_mode is not None and mode != self._retry_mode and not smaller:
                self._say(vae_escalation_message(mode, encode))
            else:
                self._say(vae_retry_message(mode, smaller, encode))
            self._retry_mode = mode
            return
        if _NO_PROJECTION.search(text):
            if not self._no_preview_said:
                self._no_preview_said = True
                self.flush()
                self._say(NO_PREVIEW)
            return
        if any(p.search(text) for p in _PRECURSORS):
            self._pending.append(text)
            return
        self.flush()
        self._raw(text)

    def sampling(self) -> None:
        """Sampling is running again: held lines were not part of a decode
        retry, so show them."""
        self._retry_mode = None
        self.flush()

    def budget_retry(self) -> None:
        """The generation is retried without its VRAM budget: drop the held
        lines of the refused attempt. Call ``flush`` when an attempt starts, so
        only that attempt's lines are held here."""
        self._pending.clear()
        self._retry_mode = None

    def flush(self) -> None:
        """Show every held line unchanged. Call when the job ends."""
        pending, self._pending = self._pending, []
        if self._is_cancelled():
            return
        for text in pending:
            self._raw(text)
