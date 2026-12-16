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
import re
import time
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
# Fewest non-blank characters a cut line's start needs to place the content that
# begins with it.
_MIN_FRAGMENT = 3
# Fewest non-blank characters a repeated block of kept lines needs to be dropped
# from the start of new content without asking.
_MIN_BLOCK = 8
# Seconds a file of kept lines is left before the next run deletes it.
MAX_AGE_S = 7 * 24 * 3600
_START_LINE_RE = re.compile(
    r'(?:"start_line"\s*:\s*"?|<parameter=start_line>\s*|start_line:\s*(?:<\|"\|>)?)(\d+)')


@dataclass
class Kept:
    """What is kept of a cut ``write_file``: *text*, its complete lines;
    *fragment*, the start of the line the cut fell in; *stalls*, the cuts in a
    row that added no complete line; *stored*, the file it is kept in (None in
    memory only); *held*, the content of a later call that could not be placed
    without a ``start_line`` (None when none); *target*, the state of the
    target file when the lines were kept (:func:`file_state`)."""
    text: str = ""
    fragment: str = ""
    stalls: int = 0
    stored: Optional[Path] = None
    held: Optional[str] = None
    target: Optional[tuple] = None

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


def split_lines(text: str) -> list[str]:
    """*text* split after every newline only, each line keeping it."""
    parts = text.split("\n")
    out = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        out.append(parts[-1])
    return out


def call_start(body: str, openers, path: str) -> Optional[int]:
    """Where the cut ``write_file`` call for *path* at the end of *body* begins:
    the last opener of *openers* before the last ``write_file`` name that is
    followed by *path* within 300 characters, at most 64 characters before
    that name. None when no such name or opener is found."""
    name = -1
    for i in (m.start() for m in re.finditer("write_file", body)):
        if path in body[i:i + 300]:
            name = i
    if name < 0:
        return None
    found = [body.rfind(o, max(0, name - 64), name) for o in openers]
    found = [p for p in found if p >= 0]
    return min(found) if found else None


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


def line_number(value) -> tuple[Optional[int], bool]:
    """``(number, ok)`` of a ``start_line`` argument: an int, or a string of
    digits (a format that carries every value as text); ``(None, True)`` for
    None; ``(None, False)`` for a bool or anything else."""
    if value is None:
        return None, True
    if isinstance(value, bool):
        return None, False
    if isinstance(value, int):
        return value, True
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip()), True
    return None, False


def progress_start_line(pending: str) -> Optional[int]:
    """The ``start_line`` written in the last call of *pending*, in any tool
    format, when its digits are complete (followed by more text); else None."""
    found = list(_START_LINE_RE.finditer(pending))
    if not found or found[-1].end() >= len(pending):
        return None
    return int(found[-1].group(1))


def file_state(path: Path) -> tuple:
    """``(exists, modified ns, size)`` of *path*; ``(False, 0, 0)`` when it
    cannot be read."""
    try:
        st = path.stat()
        return True, st.st_mtime_ns, st.st_size
    except OSError:
        return False, 0, 0


def join(kept: Kept, content: str, start_line: Optional[int] = None
         ) -> tuple[Optional[str], str]:
    """``(file, "")`` for a ``write_file`` of *content* after *kept*, or
    ``(None, why)`` when it cannot tell where *content* goes and the model is
    to be asked for ``start_line``.

    With *start_line* (1-based, at most one past the kept lines): the kept lines
    before it, then *content*. Without it: *content* alone when it starts over
    (:func:`starts_over`); the kept lines then *content* without the lines it
    repeats of their end, when that repeated block occurs once in the kept lines
    and is not blank; the kept lines then *content* when it repeats none and its
    first line starts with the fragment of the cut line, that fragment has at
    least ``_MIN_FRAGMENT`` non-blank characters and no kept line starts with
    it. Any other case asks: a whole new version of the file looks the same as
    a rest without these marks."""
    lines = split_lines(kept.text)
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
    new = split_lines(content)
    k = _overlap(lines, new)
    if k:
        block = lines[-k:]
        if (len("".join(block).strip()) >= _MIN_BLOCK and _occurs_once(lines, block)):
            return kept.text + "".join(new[k:]), ""
        return None, (f"its first {k} line(s) are the same as the last kept line(s), and "
                      "those lines occur more than once in the kept part, so it is not "
                      "clear whether they are new")
    first = new[0] if new else ""
    frag = kept.fragment
    if (len(frag.strip()) >= _MIN_FRAGMENT and first.startswith(frag)
            and not any(line.startswith(frag) for line in lines)):
        return kept.text + content, ""
    return None, ("it does not show which line it starts at: it could be the rest of "
                  "the file or a whole new version of it")


def keep_more(kept: Kept, partial: str, start_line: Optional[int] = None) -> Kept:
    """*kept* after a continuation cut again whose content so far is *partial*
    and whose ``start_line`` is *start_line* (None when it named none): its
    complete lines joined (:func:`join`, with *start_line*; without one a
    restart keeps the longer of the two, an unclear join keeps *kept* as it
    was), the new cut line's fragment, and ``stalls`` counted up when no
    complete line was added, else reset."""
    lines, fragment = complete_lines(partial)
    before = kept.lines
    if start_line is not None and lines:
        joined, _why = join(kept, lines, start_line)
        text = joined if joined is not None else kept.text
    elif kept.text and starts_over(kept.text, lines):
        text = lines if len(lines) > len(kept.text) else kept.text
    else:
        joined, _why = join(kept, lines) if lines else (None, "")
        text = joined if joined is not None else kept.text
    added = text.count("\n") > before
    return Kept(text, fragment if added or not kept.fragment else kept.fragment,
                0 if added else kept.stalls + 1, kept.stored, None, kept.target)


def tail_lines(text: str, n: int = 3) -> str:
    """The last *n* lines of *text*, without its final newline."""
    return "\n".join(text.rstrip("\n").split("\n")[-n:])


def prune(root: Path, now: Optional[float] = None) -> int:
    """Delete the files under *root* (the folders of every session's kept
    lines) last changed more than ``MAX_AGE_S`` ago, and the folders left
    empty; the number of files deleted. Never raises."""
    now = time.time() if now is None else now
    gone = 0
    try:
        folders = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return 0
    for folder in folders:
        try:
            for f in folder.iterdir():
                if f.is_file() and now - f.stat().st_mtime > MAX_AGE_S:
                    f.unlink()
                    gone += 1
            if not any(folder.iterdir()):
                folder.rmdir()
        except OSError as exc:
            from localm.debuglog import logger
            logger.debug("coder: old kept lines in %s were not all deleted: %r", folder, exc)
    return gone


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
