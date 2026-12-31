# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Pure-Python unified diff applier.

Handles standard ``patch -u`` output:

    --- a/path/to/file
    +++ b/path/to/file
    @@ -OLD_START[,OLD_COUNT] +NEW_START[,NEW_COUNT] @@
     context line
    -removed line
    +added line

File-header lines (``---``/``+++``) and ``\\ No newline at end of file``
markers are tolerated but ignored.  Line numbers in ``@@`` headers are
used only as *hints*: a hunk goes where its old lines stand, at the hint or
nearest to it within 20 lines, else at the one place in the file that has them.

Public API
----------
apply_diff(original_text, diff_text) -> str
    Raises ``PatchError`` on any unrecoverable failure.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Optional

from localm import textfile

from .said_paths import quoted


# ---------------------------------------------------------------------------
#  Exceptions
# ---------------------------------------------------------------------------

class PatchError(ValueError):
    """Raised when a hunk cannot be applied."""


# ---------------------------------------------------------------------------
#  Internal hunk representation
# ---------------------------------------------------------------------------

@dataclass
class _Hunk:
    old_start: int         # 1-indexed hint from @@ header
    old_count: int         # expected number of old-side lines (context + removals)
    lines: list[str]       # diff lines, each with leading ' ', '+', or '-'


# ---------------------------------------------------------------------------
#  Parser
# ---------------------------------------------------------------------------

_HUNK_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@"
)

_EOL_RE = re.compile(r"(\r\n|\n|\r)")


def _split_lines(text: str) -> tuple[list[str], list[str]]:
    """Split *text* on CRLF, LF and CR only.

    Returns ``(texts, terms)``: each line without its terminator and the
    terminator it had (``""`` for an unterminated final line). Every other
    character, including the Unicode line separators ``str.splitlines`` honours,
    stays inside the line text.
    """
    parts = _EOL_RE.split(text)
    texts = parts[0:-1:2]
    terms = parts[1::2]
    if parts[-1] != "":
        texts.append(parts[-1])
        terms.append("")
    return texts, terms


def _parse_hunks(diff_text: str) -> list[_Hunk]:
    """Parse a unified diff string into a list of _Hunk objects.

    An empty line inside a hunk is a blank context line whose leading space was
    lost (``git apply`` accepts it the same way). It counts as context when more
    diff lines follow it in the hunk, or when the header counts still expect it.
    """
    hunks: list[_Hunk] = []
    current: Optional[_Hunk] = None
    new_count = 0
    in_hunk = False
    pending_blank = 0

    def _close() -> None:
        nonlocal pending_blank
        assert current is not None
        if pending_blank:
            seen_old = sum(1 for l in current.lines if l.startswith((" ", "-")))
            seen_new = sum(1 for l in current.lines if l.startswith((" ", "+")))
            room = min(current.old_count - seen_old, new_count - seen_new)
            current.lines.extend([" "] * max(0, min(pending_blank, room)))
        pending_blank = 0
        hunks.append(current)

    for line in _split_lines(diff_text)[0]:
        m = _HUNK_RE.match(line)
        if not in_hunk:
            # Outside a hunk: skip file headers and noise
            if line.startswith(("--- ", "+++ ")):
                continue
            if m:
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                current = _Hunk(old_start=int(m.group(1)), old_count=old_count, lines=[])
                in_hunk = True
        else:
            assert current is not None
            if m:
                # New hunk starts - save current and open next
                _close()
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                current = _Hunk(old_start=int(m.group(1)), old_count=old_count, lines=[])
            elif line == "":
                pending_blank += 1
            elif line.startswith((" ", "+", "-")):
                current.lines.extend([" "] * pending_blank)
                pending_blank = 0
                current.lines.append(line)
            elif line.startswith("\\"):
                # "\ No newline at end of file" - silently ignore
                pass
            # Unrecognised lines are silently skipped

    if current is not None:
        _close()

    return hunks


# ---------------------------------------------------------------------------
#  Fuzzy-match hunk position
# ---------------------------------------------------------------------------

def _old_side(hunk: _Hunk) -> list[str]:
    """Lines that must be present in the original (context + removed)."""
    return [l[1:] for l in hunk.lines if l.startswith((" ", "-"))]


def _places(lines: list[str], wanted: list[str]) -> list[int]:
    """The 0-based places in *lines* where all of *wanted* stand."""
    return [at for at in range(len(lines) - len(wanted) + 1) if lines[at : at + len(wanted)] == wanted]


def _find_hunk_position(
    orig: list[str],
    hunk: _Hunk,
    *,
    fuzz: int = 20,
) -> Optional[int]:
    """
    Find the 0-indexed position in *orig* where *hunk*'s old-side matches.

    Tries the hint first, then ±fuzz lines around it, then the whole file.
    Returns None when nothing matches, or when only places further off than
    *fuzz* match and there are several or the old side is blanks and brackets.
    """
    old_lines = _old_side(hunk)
    n = len(old_lines)

    if n == 0:
        # Pure insertion - no context to match; trust the hint
        return max(0, hunk.old_start - 1)

    def matches(pos: int) -> bool:
        return (
            0 <= pos
            and pos + n <= len(orig)
            and orig[pos : pos + n] == old_lines
        )

    hint = hunk.old_start - 1  # convert to 0-indexed

    # Exact hint
    if matches(hint):
        return hint

    # Expanding search around the hint
    for delta in range(1, fuzz + 1):
        if matches(hint + delta):
            return hint + delta
        if matches(hint - delta):
            return hint - delta

    places = _places(orig, old_lines)
    return places[0] if len(places) == 1 and any(c.isalnum() for c in "".join(old_lines)) else None


# ---------------------------------------------------------------------------
#  What a hunk that does not match tells the model
# ---------------------------------------------------------------------------

_SHOWN_EXPECTED = 8
_SHOWN_FILE = 8


def _closest_index(text: str, old: str, min_score: float = 0.55) -> int:
    """The 0-based line of *text* most like the first non-blank line of *old*
    (what a failed ``old`` string was probably meant to match), or -1 when no
    line is similar enough to help."""
    text_lines = textfile.lines(text)
    old_lines = [l for l in textfile.lines(old) if l.strip()]
    if not text_lines or not old_lines:
        return -1
    probe = old_lines[0].strip()
    best_i, best_score = -1, 0.0
    for i, line in enumerate(text_lines):
        score = difflib.SequenceMatcher(None, probe, line.strip()).ratio()
        if score > best_score:
            best_i, best_score = i, score
    return best_i if best_i >= 0 and best_score >= min_score else -1


def closest_snippet(text: str, old: str, min_score: float = 0.55) -> str:
    """
    Find the file region most similar to a failed `old` string and return a
    short line-numbered snippet of it, so the model can see exactly how the
    real text differs (usually whitespace or a changed identifier).
    Returns "" when nothing is similar enough to help.
    """
    best_i = _closest_index(text, old, min_score)
    if best_i < 0:
        return ""
    text_lines = textfile.lines(text)
    old_lines = [l for l in textfile.lines(old) if l.strip()]
    start = max(0, best_i - 1)
    end = min(len(text_lines), best_i + len(old_lines) + 1)
    return quoted("\n".join(f"{n + 1:4d}: {text_lines[n]}" for n in range(start, end)))


def _first_difference(expected: list[str], lines: list[str], base: int) -> str:
    """One sentence on how the first of *expected* that differs from the file
    line it faces (*lines* from the 0-based *base* on) differs from it; "" when
    they all match."""
    for k, want in enumerate(expected):
        at = base + k
        if at < 0:
            continue
        if at >= len(lines):
            return f"The file ends at line {len(lines)}, before the diff's line {k + 1}."
        have = lines[at]
        if have == want:
            continue
        number = at + 1
        if have.rstrip() == want.rstrip():
            if have != have.rstrip():
                return (f"Line {number} of the file ends in whitespace the diff "
                        f"line does not have ({have[len(have.rstrip()):]!r}).")
            return (f"The diff line {k + 1} ends in whitespace line {number} of "
                    f"the file does not have ({want[len(want.rstrip()):]!r}).")
        if have.strip() == want.strip():
            return (f"Line {number} of the file is indented by "
                    f"{have[:len(have) - len(have.lstrip())]!r} where the diff "
                    f"has {want[:len(want) - len(want.lstrip())]!r}.")
        if have.split() == want.split():
            return (f"Line {number} of the file has other spacing inside the line "
                    f"than the diff: {quoted(repr(have.strip()))} against {quoted(repr(want.strip()))}.")
        return (f"Line {number} of the file reads {quoted(repr(have.strip()))} where the "
                f"diff has {quoted(repr(want.strip()))}.")
    return ""


def _hunk_miss(number: int, hunk: _Hunk, start: int, lines: list[str], file: list[str]) -> str:
    """The error for hunk *number* whose old side was found nowhere near line
    *start* (1-based) of *lines*: the lines the diff expects, the file's own
    lines at that place, and the closest match elsewhere, so the model can copy
    the real text. The closest line is found as an ``edit_file`` miss finds it
    (:func:`closest_snippet`). Lines that stand further off in *file*: where."""
    expected = _old_side(hunk)
    if _places(lines, expected) and (places := [str(at + 1) for at in _places(file, expected)]):
        return (f"Hunk {number} (near line {hunk.old_start}) could not be applied - its lines do not stand near there, but at "
                f"line {', '.join(places[:_SHOWN_FILE])}{' and more' * (len(places) > _SHOWN_FILE)}. Put the line you mean "
                "into the @@ header, or add lines around it to the hunk that stand only there.")
    count = len(expected)
    shown = expected[:_SHOWN_EXPECTED]
    more = f"\n  ... and {count - len(shown)} more" if count > len(shown) else ""
    out = [f"Hunk {number} (near line {hunk.old_start}) could not be applied - "
           "the file does not hold the lines the diff expects there.",
           f"The diff expects these {count} line(s):",
           quoted("\n".join(f"  | {l}" for l in shown)) + more]
    first = max(1, min(start, max(len(lines), 1)))
    last = min(len(lines), first + max(count, 1) - 1, first + _SHOWN_FILE - 1)
    if last >= first:
        out.append(f"The file at lines {first}-{last} reads:")
        out.append(quoted("\n".join(f"{n:4d}: {lines[n - 1]}" for n in range(first, last + 1))))
    else:
        out.append(f"The file has only {len(lines)} line(s).")
    text = "\n".join(lines)
    wanted = "\n".join(expected)
    near = _closest_index(text, wanted)
    lead = next((k for k, l in enumerate(expected) if l.strip()), 0)
    base = first - 1
    if near >= 0:
        if not first - 1 <= near - lead < first - 1 + max(count, 1):
            out.append("Closest match in the file:\n" + closest_snippet(text, wanted))
        base = near - lead
    diff = _first_difference(expected, lines, base)
    if diff:
        out.append(diff)
    out.append("Copy the file's lines exactly into the diff (context lines included), "
               "or use edit_file for a small change.")
    return "\n".join(out)


# ---------------------------------------------------------------------------
#  Applier
# ---------------------------------------------------------------------------

def apply_diff(original_text: str, diff_text: str) -> str:
    """
    Apply *diff_text* (unified diff format) to *original_text*.

    Returns the patched text.
    Raises ``PatchError`` if a hunk cannot be applied.
    """
    hunks = _parse_hunks(diff_text)
    if not hunks:
        raise PatchError("No hunks found in the diff string.")

    texts, terms = _split_lines(original_text)
    default_eol = terms[0] if terms and terms[0] else "\n"
    result: list[str] = list(texts)
    result_terms: list[Optional[str]] = list(terms)
    offset = 0  # cumulative line-count delta from hunks already applied

    for idx, hunk in enumerate(hunks):
        hint_with_offset = hunk.old_start - 1 + offset
        adjusted_hunk = _Hunk(
            old_start=hint_with_offset + 1,  # _find uses 1-indexed old_start
            old_count=hunk.old_count,
            lines=hunk.lines,
        )
        pos = _find_hunk_position(result, adjusted_hunk)
        if pos is None:
            raise PatchError(_hunk_miss(idx + 1, hunk, adjusted_hunk.old_start, result, texts))

        old_count = len([l for l in hunk.lines if l.startswith((" ", "-"))])
        new_lines = [l[1:] for l in hunk.lines if l.startswith((" ", "+"))]

        # A line that replaces an old one keeps that line's terminator; lines
        # beyond the old span take their terminator from the line above.
        replaced_terms = result_terms[pos : pos + old_count]
        new_terms = [
            replaced_terms[i] if i < len(replaced_terms) else None
            for i in range(len(new_lines))
        ]
        result[pos : pos + old_count] = new_lines
        result_terms[pos : pos + old_count] = new_terms
        offset += len(new_lines) - old_count

    ended_with_newline = bool(terms) and terms[-1] != ""
    if not result:
        return default_eol if ended_with_newline else ""

    last = len(result) - 1
    pieces: list[str] = []
    prev_term = default_eol
    for i, line in enumerate(result):
        term = result_terms[i]
        if i == last and not ended_with_newline:
            term = ""
        elif not term:
            term = prev_term
        prev_term = term or prev_term
        pieces.append(line + term)
    return "".join(pieces)
