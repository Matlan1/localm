# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a session without shell rights is told where a text of localm's own names a
path of this computer. Never for the content of a file."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import re
import sys
from pathlib import Path
from typing import Callable, Iterator, Optional

# One separator of a path as a text may write it: /, \, or the doubled \\ of a repr.
_SEPARATOR = r"(?:\\\\|\\|/)"
# What may not stand around a whole path.
_BEFORE = r"(?<![\w.\\/-])"
_AFTER = r"(?![\w\\/-]|\.\w)"
# The longest string of an argument that is also read as one path as a whole.
_WHOLE_MAX = 4096

# Rewrites a line a tool adds to its own output; set while a call of a session
# without shell rights runs.
_teller: contextvars.ContextVar[Optional[Callable[[str], str]]] = contextvars.ContextVar(
    "coder_path_teller", default=None)
# What the messages of such a call quote of a file or of the call's own text.
_quotes: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar(
    "coder_path_quotes", default=None)


def _words_of(given: object) -> Iterator[str]:
    """Every string of *given*, the arguments of a call, that holds a path
    separator, and every word of it that does."""
    if isinstance(given, str):
        whole = [given] if len(given) <= _WHOLE_MAX and "\n" not in given else []
        for word in whole + re.split(r"[\s'\"`]+", given):
            word = word.strip().strip("()[]{}<>,;:")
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


def _rewritten(text: str, cwd: Path, scrub: Callable[[str], str]) -> str:
    """*text* with a path below the project folder *cwd* written from that folder,
    the folder itself ".", and every other absolute path replaced by *scrub*."""
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    for folder in _folder_patterns(cwd):
        text = re.sub(_BEFORE + folder + _SEPARATOR + r"(?=[^\\/\s'\"])", "", text, flags=flags)
        text = re.sub(_BEFORE + folder + _SEPARATOR + "?" + _AFTER, ".", text, flags=flags)
    return scrub(text)


def quoted(fragment: str) -> str:
    """*fragment*, which a message of localm's own quotes from a file or from the
    call's text, unchanged; during a call of a session without shell rights
    (``telling``) ``told`` leaves it as it is. It must hold what delimits it
    (backticks, quotes, a line number), so that no path of the message can hold
    it in part."""
    quotes = _quotes.get()
    if quotes is not None and fragment:
        quotes.add(fragment)
    return fragment


def told(text: str, cwd: Path, given: object = None) -> str:
    """*text* as a session without shell rights is told it: a path below the project
    folder *cwd* written from that folder, the folder itself ".", and every other
    absolute path of this computer replaced (``pathscrub.scoped_path_scrubber``).
    What the running call quoted (``quoted``) stays as it is. A path that stands
    word for word both in *text* and in *given*, the call's own arguments, is put
    back where the result holds its rewritten form. Only words of *given* are ever
    put back."""
    quotes = _quotes.get()
    if not text or not quotes:
        return _told_plain(text, cwd, given)
    parts = re.split("(" + "|".join(re.escape(q) for q in sorted(quotes, key=len, reverse=True)) + ")", text)
    return "".join(part if i % 2 else _told_plain(part, cwd, given) for i, part in enumerate(parts))


def _told_plain(text: str, cwd: Path, given: object) -> str:
    """``told`` for a *text* that quotes nothing."""
    if not text:
        return text
    from localm.pathscrub import scoped_path_scrubber

    scrub = scoped_path_scrubber()
    said = _rewritten(text, cwd, scrub)
    own: dict[str, str] = {}
    for word in sorted(set(_words_of(given))):
        for spelled in (word, word.replace("\\", "\\\\")):     # also as a repr writes it
            if spelled not in text or not re.search(_BEFORE + re.escape(spelled) + _AFTER, text):
                continue
            short = _rewritten(spelled, cwd, scrub)
            if short != spelled and short in said and any(mark in short for mark in "/\\<"):
                own.setdefault(short, spelled)
    if not own:
        return said
    any_of = "|".join(re.escape(short) for short in sorted(own, key=len, reverse=True))
    return re.sub(_BEFORE + "(?:" + any_of + ")" + _AFTER, lambda found: own[found.group(0)], said)


def told_result(result, cwd: Path, given: object = None):
    """*result* (a ``ToolResult``) as a session without shell rights is told it: a
    failed one rewritten (``told``), one that succeeded as the tool gave it."""
    if result.ok:
        return result
    return dataclasses.replace(
        result, output=told(result.output, cwd, given), summary=told(result.summary, cwd, given),
        shown=None if result.shown is None else told(result.shown, cwd, given))


@contextlib.contextmanager
def telling(restricted: bool, cwd: Path, given: object = None) -> Iterator[None]:
    """While this runs, for a *restricted* session, ``as_told`` rewrites (``told``)
    the lines a tool adds to its own output, and ``told`` leaves what ``quoted``
    was given as it is. *cwd* and *given* are those of the call."""
    if not restricted:
        yield
        return
    token = _teller.set(lambda line: told(line, cwd, given))
    quotes = _quotes.set(set())
    try:
        yield
    finally:
        _quotes.reset(quotes)
        _teller.reset(token)


def as_told(line: str) -> str:
    """*line*, one of localm's own that a tool adds to its output, as the session of
    the running call is told it (``telling``)."""
    teller = _teller.get()
    return teller(line) if teller else line
