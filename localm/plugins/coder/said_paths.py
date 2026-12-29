# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a session without shell rights is told where a text of localm's own names a
path of this computer. Never for the content of a file."""

from __future__ import annotations

import dataclasses
import re
import sys
from pathlib import Path
from typing import Iterator

# One separator of a path as a text may write it: /, \, or the doubled \\ of a repr.
_SEPARATOR = r"(?:\\\\|\\|/)"
# What may not stand around a whole path or a whole word of one.
_BEFORE = r"(?<![\w.\\/-])"
_AFTER = r"(?![\w\\/-]|\.\w)"
# The line a write adds about a file it could not replace in one step.
_IN_PLACE = "\n[not atomic] "


def _words_of(given: object) -> Iterator[str]:
    """Every word holding a path separator in the strings of *given*, the
    arguments of a call."""
    if isinstance(given, str):
        for word in re.split(r"[\s'\"`]+", given):
            word = word.strip("()[]{}<>,;:")
            if len(word) > 2 and ("/" in word or "\\" in word):
                yield word
    elif isinstance(given, dict):
        for value in given.values():
            yield from _words_of(value)
    elif isinstance(given, (list, tuple)):
        for value in given:
            yield from _words_of(value)


def _folder_patterns(cwd: Path) -> list[str]:
    """The project folder *cwd* as a regex, as given and resolved."""
    spelled = {str(cwd)}
    try:
        spelled.add(str(cwd.resolve()))
    except OSError:
        pass
    return [_SEPARATOR.join(re.escape(part) for part in re.split(r"[\\/]", folder.rstrip("\\/")))
            for folder in sorted(spelled, key=len, reverse=True) if folder.rstrip("\\/")]


def told(text: str, cwd: Path, given: object = None) -> str:
    """*text* as a session without shell rights is told it: a path below the project
    folder *cwd* written from that folder, the folder itself ".", and every other
    absolute path of this computer replaced (``pathscrub.scoped_path_scrubber``).
    A word of *given*, the call's own arguments, that stands in *text* as it is
    stays as it is."""
    if not text:
        return text
    from localm.pathscrub import scoped_path_scrubber

    kept: list[str] = []
    for word in sorted(set(_words_of(given)), key=len, reverse=True):
        def keep(found: re.Match) -> str:
            kept.append(found.group(0))
            return f"\x00{len(kept) - 1}\x00"
        for spelled in (word, word.replace("\\", "\\\\")):     # also as a repr writes it
            text = re.sub(_BEFORE + re.escape(spelled) + _AFTER, keep, text)
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    for folder in _folder_patterns(cwd):
        text = re.sub(_BEFORE + folder + _SEPARATOR + r"(?=[^\\/\s'\"])", "", text, flags=flags)
        text = re.sub(_BEFORE + folder + _SEPARATOR + "?" + _AFTER, ".", text, flags=flags)
    text = scoped_path_scrubber()(text)
    return re.sub("\x00(\\d+)\x00", lambda found: kept[int(found.group(1))], text)


def told_note(output: str, cwd: Path, given: object = None) -> str:
    """The output of a call that succeeded: only the line about a file written in
    place is rewritten (``told``), the rest is as the tool gave it."""
    head, mark, note = output.rpartition(_IN_PLACE)
    return head + mark + told(note, cwd, given) if mark else output


def told_result(result, cwd: Path, given: object = None):
    """*result* (a ``ToolResult``) as a session without shell rights is told it."""
    if result.ok:
        return dataclasses.replace(result, output=told_note(result.output, cwd, given))
    return dataclasses.replace(result, output=told(result.output, cwd, given),
                               summary=told(result.summary, cwd, given))
