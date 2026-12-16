# SPDX-License-Identifier: AGPL-3.0-or-later
"""The kept part of a ``write_file`` call a reply ended in the middle of.

A cut ``write_file`` keeps the complete lines of its content (:class:`Kept`);
the next ``write_file`` of the same path is joined to them (:func:`join`), so the
call goes on from where it was cut instead of from the first line. The target
file is written only by a complete call. Where the join cannot tell which kept
line the new content follows, it asks for ``start_line`` instead of guessing.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Characters of the kept part a new content must start with to count as the
# whole file sent again.
_RESTART_PROBE = 200
# Most kept lines a new content is compared with for a repeated end.
_MAX_OVERLAP = 50
# Cuts in a row that keep no new line before the run stops.
MAX_STALLS = 2


@dataclass
class Kept:
    """What is kept of a cut ``write_file``: *text*, its complete lines;
    *fragment*, the start of the line the cut fell in; *stalls*, the cuts in a
    row that added no complete line; *stored*, the file it is kept in (None in
    memory only)."""
    text: str = ""
    fragment: str = ""
    stalls: int = 0
    stored: Optional[Path] = None

    @property
    def lines(self) -> int:
        return self.text.count("\n")


def path_key(path: str) -> str:
    """The key a kept part is stored under for *path*: normalised, with
    forward slashes."""
    return os.path.normpath(path.strip()).replace("\\", "/")


def complete_lines(text: str) -> tuple[str, str]:
    """``(lines, fragment)``: *text* up to and including its last newline, and
    the rest after it."""
    end = text.rfind("\n")
    return (text[:end + 1], text[end + 1:]) if end >= 0 else ("", text)


def starts_over(kept: str, content: str) -> bool:
    """True when *content* begins the file again: it starts with the first
    ``_RESTART_PROBE`` characters of *kept* (all of *kept* when shorter), or is
    itself a non-empty start of them that is longer than one line."""
    probe = kept[:_RESTART_PROBE]
    if not probe or not content:
        return False
    if content.startswith(probe):
        return True
    return probe.startswith(content) and "\n" in content.rstrip("\n")


def _overlap(kept_lines: list[str], new_lines: list[str]) -> int:
    """The most lines (up to ``_MAX_OVERLAP``) that end *kept_lines* and start
    *new_lines*; 0 when none."""
    for k in range(min(len(kept_lines), len(new_lines), _MAX_OVERLAP), 0, -1):
        if kept_lines[-k:] == new_lines[:k]:
            return k
    return 0


def _occurs_once(kept_lines: list[str], block: list[str]) -> bool:
    k = len(block)
    return sum(1 for i in range(len(kept_lines) - k + 1) if kept_lines[i:i + k] == block) == 1


def join(kept: Kept, content: str, start_line: Optional[int] = None
         ) -> tuple[Optional[str], str]:
    """``(file, "")`` for a ``write_file`` of *content* after *kept*, or
    ``(None, why)`` when it cannot tell where *content* goes and the model is
    to be asked for ``start_line``.

    With *start_line* (1-based, at most one past the kept lines): the kept lines
    before it, then *content*. Without it: *content* alone when it starts over
    (:func:`starts_over`); the kept lines then *content* without the lines it
    repeats of their end, when that repeated block occurs once in the kept lines
    and is not blank; the kept lines then *content* when it repeats none and
    its first line starts with the fragment of the cut line (or there was
    none). Any other case asks."""
    lines = kept.text.splitlines(keepends=True)
    n = len(lines)
    if start_line is not None:
        if not 1 <= start_line <= n + 1:
            return None, (f"start_line {start_line} is outside the {n} kept line(s); "
                          f"it is at most {n + 1}")
        return "".join(lines[:start_line - 1]) + content, ""
    if not kept.text:
        return content, ""
    if starts_over(kept.text, content):
        return content, ""
    new = content.splitlines(keepends=True)
    k = _overlap(lines, new)
    if k:
        block = lines[-k:]
        if "".join(block).strip() and _occurs_once(lines, block):
            return kept.text + "".join(new[k:]), ""
        return None, (f"its first {k} line(s) are the same as the last kept line(s), and "
                      "those lines occur more than once in the kept part, so it is not "
                      "clear whether they are new")
    first = new[0] if new else ""
    if kept.fragment.strip() and not first.startswith(kept.fragment):
        return None, (f"the cut line began with {kept.fragment!r} and the content does "
                      "not, so it is not clear which line it starts at")
    return kept.text + content, ""


def keep_more(kept: Kept, partial: str) -> Kept:
    """*kept* after a continuation cut again whose content so far is *partial*:
    its complete lines joined (:func:`join`; a restart keeps the longer of the
    two, an unclear join keeps *kept* as it was), the new cut line's fragment,
    and ``stalls`` counted up when no complete line was added, else reset."""
    lines, fragment = complete_lines(partial)
    before = kept.lines
    if kept.text and starts_over(kept.text, lines):
        text = lines if len(lines) > len(kept.text) else kept.text
    else:
        joined, _why = join(kept, lines) if lines else (None, "")
        text = joined if joined is not None else kept.text
    added = text.count("\n") > before
    return Kept(text, fragment if added or not kept.fragment else kept.fragment,
                0 if added else kept.stalls + 1, kept.stored)


def tail_lines(text: str, n: int = 3) -> str:
    """The last *n* lines of *text*, without its final newline."""
    return "\n".join(text.rstrip("\n").split("\n")[-n:])


def store(folder: Path, path: str, text: str) -> Optional[Path]:
    """Write *text* to the file in *folder* kept for *path* (its name is a hash
    of the path; the folder is created owner-only where the OS supports it) and
    return it; None when it could not be written."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(folder, 0o700)
        except OSError as exc:
            from localm.debuglog import logger
            logger.debug("coder: the folder of kept lines keeps its default access (%r)", exc)
        name = hashlib.sha256(path_key(path).encode("utf-8")).hexdigest()[:16]
        target = folder / f"{name}-{Path(path).name}"
        target.write_text(text, encoding="utf-8", newline="")
        return target
    except OSError:
        return None
