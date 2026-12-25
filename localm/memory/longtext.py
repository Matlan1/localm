# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a fact of more than SHORT_TEXT_LEN characters stands in a line of a memory file.

A version that knows only short facts reads ``text``, so that holds the beginning, and the
whole stands in ``meta["full_text"]``, which such a version keeps. ``split_line`` writes
such a line and ``join_line`` reads it; nothing else knows of the two halves."""

from __future__ import annotations

import re
from typing import Optional

#: A text up to this length stands in its line as it is.
SHORT_TEXT_LEN = 500
FULL = "full_text"
_SHOWN = 490
_END_RE = re.compile(r"\[\.\.\.(?: (\d{1,6}))?\]$")


def line_key(text: str) -> str:
    """*text* with case and spacing ignored: what an older version compares two lines by."""
    return " ".join(text.split()).casefold()


def beginning(text: str, number: int = 1) -> str:
    """The first characters of *text* in one line, without the list marks an older version
    takes away, with an ending that says that more belongs to it. At most SHORT_TEXT_LEN."""
    start = " ".join(text[:_SHOWN * 4].split()).lstrip("-* ")[:_SHOWN].rstrip()
    return f"{start} [...{f' {number}' if number > 1 else ''}]".strip()


def split_line(data: dict, taken: Optional[set] = None) -> dict:
    """*data* (``MemoryRecord.to_dict``) as it is written. The beginning of a long text gets a
    number when *taken*, the ``line_key`` of the other lines, has it; its own is added."""
    text = data["text"]
    if len(text) <= SHORT_TEXT_LEN:
        return data
    number, taken = 1, set() if taken is None else taken
    while line_key(shown := beginning(text, number)) in taken:
        number += 1
    taken.add(line_key(shown))
    return {**data, "text": shown, "meta": {**data["meta"], FULL: text}}


def join_line(data: dict) -> tuple[dict, str]:
    """A line that was read, with the whole text in ``text``, and "". When the beginning was
    changed by another version, what stands there counts and the old whole text comes second."""
    meta = data.get("meta")
    if not isinstance(meta, dict) or FULL not in meta:
        return data, ""
    full, text = meta[FULL], data.get("text")
    data = {**data, "meta": {k: v for k, v in meta.items() if k != FULL}}
    if not isinstance(full, str) or not full.strip():
        return data, ""
    if not isinstance(text, str) or not text.strip():
        return {**data, "text": full}, ""
    end = _END_RE.search(text.strip())
    if end and text.strip() == beginning(full, int(end[1] or 1)):
        return {**data, "text": full}, ""
    return data, full
