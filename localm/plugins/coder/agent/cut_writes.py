# SPDX-License-Identifier: AGPL-3.0-or-later
"""The kept part of a ``write_file`` call a reply ended in the middle of.

A cut ``write_file`` keeps the complete lines of its content (:class:`Kept`);
the next ``write_file`` of the same path is joined to them (:func:`join`), so the
call goes on from where it was cut instead of from the first line. The target
file is written only by a complete call. Nothing is inferred from the content:
the model names with ``start_line`` whether it sends the rest (the line after the
kept ones) or the whole file again (line 1), and is asked when it does not.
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
    """True when *content* is the whole file again: it starts with the first
    ``_RESTART_PROBE`` characters of *kept* (all of *kept* when shorter)."""
    probe = kept[:_RESTART_PROBE]
    return bool(probe) and content.startswith(probe)


def question(kept_lines: int) -> str:
    """The question that asks the model which of the two it sends, after
    *kept_lines* kept lines."""
    return (f"Is this the rest (start_line {kept_lines + 1}) or the whole file again "
            "(start_line 1)?")


def options(path: str, kept_lines: int) -> str:
    """The two ways to go on with a cut write_file of *path* after *kept_lines*
    kept lines, in the words every note uses."""
    return (f"write_file for {path} with start_line {kept_lines + 1} and only the lines "
            f"from line {kept_lines + 1} on (the rest), or with start_line 1 and the "
            "whole file again")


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


def standing(name: str, kept: Kept, target: Optional[Path]) -> str:
    """What is so about the file *name* whose ``write_file`` was cut off and never
    completed, read from the file *target* itself (None for one outside the working
    folder, which is not looked at). "" when there was no such file at the cut and
    there is one now that begins with the kept lines and goes on after them."""
    cut = "its write_file was cut off"
    if target is None:
        return f"{name} is outside the project folder and was not looked at: {cut}"
    if not target.is_file():
        return f"{name} does not exist: {cut}"
    if file_state(target) == kept.target:
        return f"{name} is NOT written: {cut}"
    if not (kept.target and kept.target[0]):
        try:
            with target.open(encoding="utf-8", errors="replace") as f:
                text = f.read(len(kept.text) + 1)
        except OSError:
            text = ""
        if text == kept.text:
            return f"{name} holds only the lines from before the cut: {cut}"
        if text.startswith(kept.text):
            return ""
    return (f"{name} was written another way after {cut}, and was not compared with "
            "what the cut call held")


def join(kept: Kept, content: str, start_line: Optional[int] = None,
         confirmed: bool = False) -> tuple[Optional[str], str]:
    """``(file, "")`` for a ``write_file`` of *content* after *kept*, or
    ``(None, why)`` when the model is to be asked (*why* ends with the
    question to put).

    With *start_line* (1-based, at most one past the kept lines): the kept lines
    before it, then *content*. Asked instead when *start_line* is one past the
    kept lines and the first lines of *content* are the last kept lines again,
    unless *confirmed* (the model named this start_line for content it was
    already asked about). Without *start_line*: *content* alone when it is the
    whole file again (:func:`starts_over`) or nothing is kept; any other content
    is asked about (:func:`question`), never inferred."""
    lines = split_lines(kept.text)
    n = len(lines)
    if start_line is None:
        if not kept.text or starts_over(kept.text, content):
            return content, ""
        return None, "it names no start_line. " + question(n)
    if not 1 <= start_line <= n + 1:
        return None, f"start_line {start_line} is outside the {n} kept line(s). " + question(n)
    if start_line == n + 1 and not confirmed:
        k = _overlap(lines, split_lines(content))
        if k:
            return None, (f"its first {k} line(s) are the same as the last kept line(s). "
                          f"If they are those lines again, the start_line is {n + 1 - k}; "
                          f"if they are new lines, it is {n + 1}. Which is it?")
    return "".join(lines[:start_line - 1]) + content, ""


def keep_more(kept: Kept, partial: str, start_line: Optional[int] = None) -> Kept:
    """*kept* after a continuation cut again whose content so far is *partial*
    and whose ``start_line`` is *start_line* (None when it named none): its
    complete lines placed at *start_line* as written; without one, the longer
    of the two when *partial* is the whole file again, else *kept* as it was.
    The new cut line's fragment goes with it, and ``stalls`` counts up when no
    complete line was added, else it is reset."""
    lines, fragment = complete_lines(partial)
    before = kept.lines
    text = kept.text
    if start_line is not None and lines:
        joined, _why = join(kept, lines, start_line, confirmed=True)
        text = joined if joined is not None else kept.text
    elif kept.text and starts_over(kept.text, lines):
        text = lines if len(lines) > len(kept.text) else kept.text
    elif not kept.text:
        text = lines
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
