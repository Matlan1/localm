"""Takes the parts of a text between a start mark and an end mark away, reading it once from front to back."""
from __future__ import annotations

import re

# The rest of a text in quotes, from behind its first quote up to the last one, the end of the line or a lone backslash.
IN_LINE = {quote: re.compile(rf"(?:\\.|[^{quote}\\\n])*+") for quote in "\"'"}


def without(text: str, start: str, end: str) -> str:
    """*text* without each part from the pattern *start* to the next *end*, in which ``\\1`` stands for the first group of
    *start*. A start mark with no end mark behind it stays."""
    kept, at, never = [], 0, set()
    for found in re.finditer(start, text):
        mark = found.expand(end)
        if found.start() < at or mark in never:
            continue
        stop = text.find(mark, found.end())
        if stop < 0:
            never.add(mark)
            continue
        kept.append(text[at:found.start()])
        at = stop + len(mark)
    return "".join(kept) + text[at:]


def without_comments(text: str, strings: dict[str, re.Pattern[str]]) -> str:
    """*text* without its ``//`` and ``/* */`` comments. A comment mark in one of the *strings* (the pattern of what follows
    the first quote, for each quote) is none; a quote or a ``/*`` that nothing ends stays as it stands."""
    marks = re.compile("|".join(["//", r"/\*", *strings]))
    kept, at, here, ended = [], 0, 0, {}
    while found := marks.search(text, here):
        mark, start = found.group(), found.start()
        here = start + 1
        if start < ended.get(mark, 0):
            continue
        if mark in strings:
            quoted = strings[mark].match(text, here)
            stop = quoted.end() if quoted else here
            if text.startswith(mark, stop):
                here = stop + 1
            else:
                ended[mark] = stop
            continue
        stop = text.find("\n", start) if mark == "//" else text.find("*/", start + 2) + 2
        if stop == 1:
            ended[mark] = len(text)
            continue
        kept.append(text[at:start])
        at = here = stop if stop >= 0 else len(text)
    return "".join(kept) + text[at:]


# The parts of the pattern of a glob that stand for a star of it, each with the form that takes as little as it can.
_STARS = {"[^/]*": "[^/]*?", ".*": ".*?", "(?:.*/)?": "(?:.*?/)??", "(?:[^/]+/)*": "(?:[^/]+/)*?"}
_FOLDERS = ("(?:.*/)?", "(?:[^/]+/)*")


def _whole_folders(parts: list[str]) -> bool:
    """Whether *parts* stand for whole folders of a path, each with a character that is no star."""
    folders: list[list[str]] = [[]]
    for part in parts:
        folders += [[]] if part == "/" else []
        folders[-1] += [part] if part != "/" else []
    return not folders.pop() and all(any(part not in _STARS for part in folder) for folder in folders)


def stars_once(parts: list[str]) -> str:
    """The *parts* of the pattern of a glob as one pattern. A star keeps the first place that fits when a later star can
    take everything in between."""
    said, at = [], 0
    while at < len(parts):
        part, ends = parts[at], tuple(_STARS) if parts[at] == "[^/]*" else (*_FOLDERS, ".*")
        stop = next((n for n in range(at + 1, len(parts)) if parts[n] in ends), None)
        between = parts[at + 1:stop]
        if part in _STARS and stop and (parts[stop] == ".*" or part == parts[stop] and (
                _whole_folders(between) if part in _FOLDERS else "/" not in between)):
            said.append("(?>" + "".join(_STARS.get(one, one) for one in (part, *between)) + ")")
            at = stop
        else:
            said.append(part)
            at += 1
    return "".join(said)
