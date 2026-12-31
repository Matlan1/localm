# SPDX-License-Identifier: AGPL-3.0-or-later
"""File-system tools: read/write/edit/patch, directory listing/tree, notebook cell
edits, and content/glob search-and-replace. All paths are confined to cwd."""

from __future__ import annotations

import ast
import contextvars
import collections
import difflib
import functools
import glob as _glob
import io
import json
import os
import os.path as _os_path
import re
import stat as _stat
import textwrap
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, cast

from localm import storekit as _storekit
from localm.pathsafe import is_unc_or_device_path
from localm.storekit import IncompleteWrite
from localm.textguard import neutralise

from ..said_paths import as_told, quoted
from .base import (
    DONE, NOTHING, RESTRICTED_UNWRITABLE_MESSAGE, ToolResult, _confine, _read_budget, _truncate,
    because,
    RESTRICTED_CONFIGURED_MEMORY_MESSAGE, _is_configured_memory,
    has_other_hard_link, inside_unwritable_dir, unwritable_component,
    unwritable_file_name, unwritable_redirects,
)
# The indexer's skip and file-type tables, shared so grep and the project map
# classify files the same way.
from .. import data_guard as _data_guard
from localm import textfile
from ..indexer import _SKIP_DIRS, _TEXT_EXTS
from ..languages import ending_of, endings as _endings
from .._patch import closest_snippet as _closest_snippet
from .cutoff import unclosed_end
from .diagnostics import run_diagnostics
from ..pycheck import CheckUnavailable
from ..syntaxcheck import (CHECKED_SUFFIXES, MAX_TREE_SITTER_BYTES, compile_python,
                           current_python_judge, other_syntax_note, python_fallback_error,
                           python_fallback_note)


def _render_notebook(nb: dict) -> str:
    """Convert a parsed .ipynb dict to a human-readable text representation."""
    cells = nb.get("cells", [])
    parts: list[str] = []
    for i, cell in enumerate(cells):
        ctype  = cell.get("cell_type", "code")
        source = "".join(cell.get("source", []))
        header = f"[Cell {i} | {ctype}]"
        parts.append(header)
        parts.append(source)
        if ctype == "code":
            outputs = cell.get("outputs", [])
            if outputs:
                out_lines: list[str] = []
                for out in outputs:
                    otype = out.get("output_type", "")
                    if otype in ("stream",):
                        out_lines.extend(out.get("text", []))
                    elif otype in ("execute_result", "display_data"):
                        data = out.get("data", {})
                        if "text/plain" in data:
                            out_lines.extend(data["text/plain"])
                    elif otype == "error":
                        out_lines.append(f"{out.get('ename')}: {out.get('evalue')}")
                if out_lines:
                    parts.append("--- output ---")
                    parts.append("".join(out_lines).rstrip())
        parts.append("")
    return "\n".join(parts)


def _line_count(text: str) -> int:
    """Lines in *text* as read_file slices them (``textfile.lines``): a final
    newline ends the last line instead of starting another. An empty text is
    one empty line."""
    return max(1, len(textfile.lines(text)))


def _brackets_balanced(text: str) -> bool:
    """True when every ``[`` and ``{`` outside a JSON string is closed by its
    matching bracket and no string is left open. Iterative, so it works on
    documents nested past the interpreter's recursion limit."""
    stack: list = []
    in_string = escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            if not stack or stack.pop() != ("[" if ch == "]" else "{"):
                return False
    return not stack and not in_string


def _verify_syntax(path: Path, content: str) -> Optional[str]:
    """
    Quick offline syntax check for common file types.

    Returns a short warning string on failure, or None if everything looks fine.
    Does not raise - always safe to call after a write.
    """
    suffix = path.suffix.lower()
    if suffix == ".py":
        judge = current_python_judge(path=path)
        if judge.refuses:
            try:
                compile_python(content, str(path), judge)
                return None
            except SyntaxError as e:
                return f"Python syntax error: {e}"
            except CheckUnavailable as e:
                from localm.debuglog import logger
                logger.warning("syntax check of %s with Python %s gave no answer (%s); "
                               "checking with tree-sitter and localm's own Python",
                               path.name, judge.target or "?", e)
        error = python_fallback_error(content, str(path))
        if error:
            return (f"Python syntax error: {error} (the tree-sitter Python grammar "
                    "reports an error here too)")
    elif suffix == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as e:
            return f"JSON syntax error: {e}"
        except (ValueError, RecursionError):
            if not _brackets_balanced(content):
                return ("JSON syntax error: unbalanced brackets or an unterminated "
                        "string (too deeply nested to parse further)")
            return None
    elif suffix == ".toml":
        try:
            import tomllib  # type: ignore[import]
            tomllib.loads(content)
        except Exception as e:
            return f"TOML syntax error: {e}"
    return None


# Most lines of a Python file listed as not parsing in one syntax warning.
_FAILING_LINES_LIMIT = 8
# Most failing lines counted for that warning's total.
_FAILING_LINES_COUNT_LIMIT = 500
# Most characters parsed in all while those lines are counted.
_FAILING_LINES_PARSE_BUDGET = 2_000_000


def _parse_stand_in(line: str) -> str:
    """A line that parses in place of the Python *line*, at its indentation:
    ``if True:`` for a line that opens a block (ends with ``:``, a comment
    after it ignored), else ``pass``."""
    indent = line[:len(line) - len(line.lstrip())]
    code = line.split("#", 1)[0].rstrip()
    return indent + ("if True:" if code.endswith(":") else "pass")


# The Python judge the parses of a failing-lines note use; None compiles with
# localm's own Python.
_CHECK_JUDGE: contextvars.ContextVar = contextvars.ContextVar("coder_check_judge",
                                                              default=None)


def _compile_py(text: str) -> None:
    """Compile *text* as the Python of :data:`_CHECK_JUDGE` would
    (``syntaxcheck.compile_python``), or localm's own when none is set.
    Raises like ``compile``; ``pycheck.CheckUnavailable`` is a ``ValueError``."""
    judge = _CHECK_JUDGE.get()
    if judge is None or judge.interpreter is None:
        compile(text, "<syntax check>", "exec")
    else:
        compile_python(text, "<syntax check>", judge)


def _python_failing_lines(text: str, limit: int = _FAILING_LINES_LIMIT
                          ) -> list[tuple[int, str]]:
    """``(line number, line text)`` of up to *limit* lines of the Python source
    *text* that do not parse, in file order. Each failing line is replaced by
    ``pass`` at its own indentation and the text parsed again. The list ends at
    the first parse, at an error that names no new line, at an indentation
    error after the first line (one the replacement itself can cause), and once
    the text up to the failing lines found, summed, passes
    ``_FAILING_LINES_PARSE_BUDGET`` characters. Never raises."""
    original = text.split("\n")
    lines = list(original)
    starts = [0]
    for line in original:
        starts.append(starts[-1] + len(line) + 1)
    found: list[tuple[int, str]] = []
    parsed = 0
    while len(found) < limit and parsed <= _FAILING_LINES_PARSE_BUDGET:
        try:
            _compile_py("\n".join(lines))
            break
        except SyntaxError as e:
            number = e.lineno
            if (not number or not 1 <= number <= len(lines)
                    or any(n == number for n, _ in found)
                    or (found and isinstance(e, IndentationError))):
                break
            found.append((number, original[number - 1]))
            parsed += starts[number]
            lines[number - 1] = _parse_stand_in(lines[number - 1])
        except (ValueError, RecursionError, MemoryError):
            break
    return found


_REPAIR_NAMES_LIMIT = 4
# Most candidate names tried in each round of a dot repair.
_REPAIR_CANDIDATES = 6
# Names a dot repair never offers: Python 2 statements, whose fix is not a dot.
_REPAIR_SKIP_NAMES = frozenset({"print", "exec"})
_JOINED_NAME_RE = re.compile(r"\b([A-Za-z_]\w*) (?=[A-Za-z_])")


def _first_error_line(text: str) -> Optional[int]:
    """None when the Python source *text* parses, else the line number of its
    first syntax error (0 when the error names no line). Never raises."""
    try:
        _compile_py(text)
        return None
    except SyntaxError as e:
        return e.lineno or 0
    except (ValueError, RecursionError, MemoryError):
        return 0


def _dot_pattern(text: str, names: list[str]) -> str:
    """The search_replace pattern that matches each of *names* followed by a
    space and a name, with a lookahead that skips the Python keywords that
    follow one of *names* in *text* (``self if``) so valid code is left alone."""
    import keyword
    head = "|".join(re.escape(n) for n in names)
    after = sorted({w for w in re.findall(r"\b(?:" + head + r") ([A-Za-z_]\w*)", text)
                    if keyword.iskeyword(w) or keyword.issoftkeyword(w)})
    guard = f"(?!(?:{'|'.join(after)})\\b)" if after else ""
    return rf"\b({head}) {guard}(?=[A-Za-z_])"


def _string_and_comment_spans(text: str) -> Optional[list[tuple[int, int]]]:
    """The ``(start, end)`` offsets in *text* of its string literals (f-string
    text included) and its comments, from the tokenizer; None when *text*
    cannot be tokenized."""
    import io
    import tokenize
    starts = [0]
    for line in text.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    kinds = {tokenize.STRING, tokenize.COMMENT}
    kinds |= {getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}
    spans = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type in kinds:
                spans.append((starts[tok.start[0] - 1] + tok.start[1],
                              starts[tok.end[0] - 1] + tok.end[1]))
    except (tokenize.TokenError, SyntaxError, ValueError, IndexError):
        return None
    return spans


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in spans)


def _dot_repair(text: str, found: list[tuple[int, str]]) -> Optional[tuple[str, str]]:
    """``(pattern, replacement)`` of one search_replace call that makes the
    Python source *text* parse by putting a dot back between a name and the
    name after it (``self x`` -> ``self.x``), or None. The candidate names are
    those that stand before a space and another name outside a string literal
    or comment on the failing lines *found*, keywords and ``_REPAIR_SKIP_NAMES`` left out,
    the ``_REPAIR_CANDIDATES`` most frequent first. Each round adds one name to
    the pattern: the first candidate whose pattern moves the first syntax error
    of the repaired text later, else the first one usable at all (so the names
    of a chain such as ``self root title`` are kept one per round). At most
    ``_REPAIR_NAMES_LIMIT`` names. A pattern that matches inside a string literal
    or a comment is never used. The call is returned only when applying it to *text* gives a
    source that parses. Never raises."""
    import keyword
    if not found:
        return None
    spans = _string_and_comment_spans(text)
    if spans is None:
        return None
    starts = [0]
    for line in text.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    counts: dict[str, int] = {}
    for number, line in found:
        seen = set()
        for m in _JOINED_NAME_RE.finditer(line):
            name = m.group(1)
            if (name in seen or name in _REPAIR_SKIP_NAMES or keyword.iskeyword(name)
                    or keyword.issoftkeyword(name)
                    or _in_spans(starts[number - 1] + m.start(), spans)):
                continue
            seen.add(name)
            counts[name] = counts.get(name, 0) + 1
    candidates = [n for n, _c in sorted(counts.items(), key=lambda kv: -kv[1])]
    candidates = candidates[:_REPAIR_CANDIDATES]
    kept: list[str] = []
    first = found[0][0]
    while len(kept) < _REPAIR_NAMES_LIMIT:
        chosen: Optional[tuple[str, int]] = None
        fallback: Optional[tuple[str, int]] = None
        for name in candidates:
            if name in kept:
                continue
            pattern = _dot_pattern(text, kept + [name])
            try:
                hits = [m.start() for m in re.finditer(pattern, text)]
                repaired = re.sub(pattern, r"\1.", text)
            except re.error:
                continue
            if any(_in_spans(h, spans) for h in hits):
                continue
            error_line = _first_error_line(repaired)
            if error_line is None:
                return pattern, r"\1."
            if error_line > first:
                chosen = (name, error_line)
                break
            if fallback is None:
                fallback = (name, error_line)
        chosen = chosen or fallback
        if chosen is None:
            return None
        kept.append(chosen[0])
        first = max(first, chosen[1])
    return None


def _failing_lines_note(path: Path, text: str, rel: Optional[Path] = None) -> str:
    """For a ``.py`` *path*: the lines of *text* that do not parse, each with its
    number and its text, as lines to append to a syntax warning; "" for any
    other file type or when no line can be named. *rel* is *path* relative to
    the working directory: a search_replace call is suggested only with it."""
    if path.suffix.lower() != ".py":
        return ""
    token = _CHECK_JUDGE.set(current_python_judge(path=path))
    try:
        return _failing_lines_body(path, text, rel)
    finally:
        _CHECK_JUDGE.reset(token)


def _failing_lines_body(path: Path, text: str, rel: Optional[Path]) -> str:
    """:func:`_failing_lines_note` for a ``.py`` *path*, with the file's
    Python judge active (``_CHECK_JUDGE``)."""
    file_glob = (_glob.escape(rel.as_posix())
                 if rel is not None and not rel.is_absolute() else None)
    found = _python_failing_lines(text, _FAILING_LINES_COUNT_LIMIT)
    if not found:
        return ""
    total = len(found)
    rest = text.split("\n")
    for n, line in found:
        rest[n - 1] = _parse_stand_in(line)
    try:
        _compile_py("\n".join(rest))
        complete = True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        complete = False
    head = ("These lines do not parse; fix every one of them in one change:"
            if total > 1 else "This line does not parse:")
    rows = [f"  line {n}: {_quote_line(line.strip())}"
            for n, line in found[:_FAILING_LINES_LIMIT]]
    more = ""
    if total > _FAILING_LINES_LIMIT or not complete:
        counted = f"{total} lines" if complete else f"at least {total} lines"
        shown = min(_FAILING_LINES_LIMIT, total)
        more = f"\n  (the first {shown} of {counted} that do not parse."
        if file_glob:
            more += (" Lines that fail the same way are fixed together with one "
                     "search_replace call whose `pattern` is a regular expression "
                     f"matching all of them and whose `glob` is {file_glob}.")
        more += ")"
    repair = _dot_repair(text, found) if total > 1 and file_glob else None
    if repair:
        more += ("\nIf these lines lost the dot between names (`self root` for "
                 "`self.root`), one call fixes them all: the file parses after it "
                 "(checked on a copy). Call search_replace with "
                 f"`pattern` {repair[0]} , `replacement` {repair[1]} "
                 f"and `glob` {file_glob}, instead of writing the lines again.")
    return "\n" + head + "\n" + "\n".join(rows) + more


def _syntax_warning(path: Path, before: Optional[str], after: str,
                    change: str, rel: Optional[Path] = None) -> Optional[str]:
    """The syntax warning for *path* holding *after* (``_verify_syntax``), or
    None. *before* is the text it held before the *change* (an ``edit``, a
    ``patch`` or a ``write``; None for a new file). When *before* already had
    this error, the warning says so and where it is now, so the model fixes the
    old fault and not the lines it just wrote. *rel* is passed to
    ``_failing_lines_note``."""
    warn = _verify_syntax(path, after)
    if not warn:
        return warn
    old = (_verify_syntax(path, before)
           if before is not None and before.strip() else None)
    if not old or re.sub(r"\d+", "N", old) != re.sub(r"\d+", "N", warn):
        return warn + _failing_lines_note(path, after, rel)
    where = ""
    m = _ERROR_LINE_RE.search(warn)
    lines = after.split("\n")
    if m and 1 <= int(m.group(1)) <= len(lines):
        number = int(m.group(1))
        where = f", at line {number}: {quoted(f'`{lines[number - 1].strip()}`')}"
    if change == "write":
        return (f"{warn}\n(This error was already in the file before your write, "
                f"and the content you wrote still has it{where}; fix it in the "
                f"content.)" + _failing_lines_note(path, after, rel))
    return (f"{warn}\n(This error was already in the file before your {change}"
            f"{where}; fix it there. Your {change} did not cause it.)"
            + _failing_lines_note(path, after, rel))


_TEST_FILE_RE = re.compile(r"(^test_.+\.py$)|(^.+_test\.py$)|(^tests?\.py$)", re.IGNORECASE)


def _python_test_count(path: Path, content: str) -> Optional[int]:
    """The number of test functions (``def test*``, methods included) in the
    Python test file *path* holding *content*; None when *path* is not a
    Python test file by name or *content* does not parse."""
    if not _TEST_FILE_RE.match(path.name):
        return None
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    return sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name.startswith("test") for n in ast.walk(tree))


def _tests_removed(path: Path, before: str, after: str) -> Optional[tuple[int, int]]:
    """``(removed, had)`` when *after* holds fewer than half the test functions
    *before* did in the Python test file *path*, else None. None as well when
    either text does not parse."""
    had = _python_test_count(path, before)
    now = _python_test_count(path, after)
    if not had or now is None or now * 2 >= had:
        return None
    return had - now, had


def _with_test_shrink(result: ToolResult, changes: list) -> ToolResult:
    """*result* with a note and a summary mark for each ``(path, before, after)``
    in *changes* that left a Python test file with under half its test functions."""
    notes = []
    for path, before, after in changes:
        gone = _tests_removed(path, before, after)
        if gone:
            notes.append((path, *gone))
    if not notes:
        return result
    marks = [f"removed {n} of {had} tests" for _, n, had in notes]
    lines = [f"[test count] {p.name}: removed {n} of {had} test functions. "
             "Check the removal is intended and the tests still cover the code."
             for p, n, had in notes]
    return result.noted("\n\n" + "\n".join(lines), "; ".join(marks),
                        because("tests_removed", n=sum(n for _, n, _ in notes)))


def _with_diagnostics(result: ToolResult, cwd: Path, written: dict[Path, Optional[str]],
                      restricted: bool) -> ToolResult:
    """*result* with the syntax notes for the files *written* (:func:`_syntax_notes`) and the mistakes in the Python
    files among them (:func:`run_diagnostics`) appended. *written* maps each to its text before, None for a new file; what it had then is left out.

    The mistakes are left out for a restricted session (no process may be
    spawned). Unchanged when there is nothing to report."""
    written = {p: before and _EOL_RE.sub("\n", before) for p, before in written.items()}
    notes = _syntax_notes(written)
    if notes:
        result = result.noted("\n\n" + "\n".join(notes), "syntax note", because("syntax_note"))
    if restricted:
        return result
    block = run_diagnostics(cwd, list(written), written)
    if not block:
        return result
    if "issue(s):" not in block:
        return result.noted("\n\n" + block)
    return result.noted("\n\n" + block, "mistakes", because("mistakes"))


def _syntax_notes(written: dict[Path, Optional[str]]) -> list[str]:
    """Notes for the files in *written* (with their text before) whose syntax check cannot refuse
    a change: a ``.py`` file of a project whose Python version is not installed
    (:func:`python_fallback_note`), and other source files
    (:func:`other_syntax_note`), those without an ending by their name or first line. The text is read from disk; a file that cannot
    be read, is too large or, without an ending, is no text gets no note."""
    notes: list[str] = []
    for p, before in written.items():
        ending = ending_of(p.name)
        if ending and ending not in CHECKED_SUFFIXES:
            continue
        try:
            if p.stat().st_size > MAX_TREE_SITTER_BYTES:
                continue
            text = textfile.read_text(p)
        except OSError:
            continue
        if not ending and (ending_of(p.name, text) not in CHECKED_SUFFIXES or "\0" in text):
            continue
        if p.suffix.lower() == ".py":
            judge = current_python_judge(path=p)
            note = None if judge.refuses else python_fallback_note(p, text, judge, before)
            if note:
                notes.append(f"[syntax check] {note}")
        else:
            note = other_syntax_note(p, text, before=before)
            if note:
                notes.append(note)
    return notes


def _truncation_note(text: str, first_line: int, total_lines: int,
                     max_chars: int) -> str:
    """The notice after *text*, read from line *first_line* on, was cut to its
    head and tail by _truncate: the lines that did not arrive in full, so the
    next read can go straight to them."""
    half = max_chars // 2
    tail = len(text) - half
    first = first_line + text.count("\n", 0, half)
    last = first_line - 1 + text.count("\n", 0, tail) + (text[tail - 1] != "\n")
    return (f"\n[file truncated - lines {first}-{last} of {total_lines} are missing "
            "or cut short above; re-read specific parts with read_file(path, "
            f"offset={first}, limit=<lines>), or grep for what you need]")


_NO_NUMBERS = ("\n[The lines above carry no numbers. For line numbers call outline_file(path): it gives the first and last "
               "line of each declaration; grep gives those of a text.]")


def tool_read_file(cwd: Path, path: str, offset: int = 0, limit: int = 0,
                   _overlay=None) -> ToolResult:
    """Read a file. *offset* (1-based start line) and *limit* (max lines)
    slice big files so a truncated first read can be followed by targeted
    reads of the middle instead of re-fetching the whole file."""
    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return ToolResult.error(str(e))
    overlaid = _overlay.current(p) if _overlay is not None else None
    if overlaid is None:
        if not p.exists():
            return ToolResult.error(f"File not found: {p}")
        if not p.is_file():
            return ToolResult.error(f"Not a file: {p}")
        try:
            raw = textfile.read_text(p)
        except Exception as e:
            return ToolResult.error(str(e))
    else:
        raw = overlaid

    rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
    budget = _read_budget()

    # Render Jupyter notebooks as readable text rather than raw JSON; offset and
    # limit are ignored.
    if p.suffix == ".ipynb":
        try:
            nb   = json.loads(raw)
            text = _render_notebook(nb)
            n    = len(nb.get("cells", []))
            output, trunc = _truncate(text, budget)
            return ToolResult(
                ok=True,
                output=f"<path>{rel}</path>\n<cells>{n}</cells>\n<content>\n{output}\n</content>",
                summary=f"{rel} - {n} cells",
                truncated=trunc,
                shown=text,
            )
        except Exception:
            pass  # fall through to plain-text read if JSON is malformed

    total_lines = _line_count(raw)
    if offset or limit:
        start = max(1, int(offset) or 1)
        if start > total_lines:
            return ToolResult.error(
                f"offset {start} is past the end of {rel} ({total_lines} lines)")
        count = int(limit) if limit else total_lines
        # An empty file has no line; the fallback supplies the single empty line
        # _line_count reports.
        all_lines = textfile.lines(raw, keepends=True) or [""]
        sliced = all_lines[start - 1:start - 1 + count]
        end = start + len(sliced) - 1
        text = "".join(sliced)
        output, trunc = _truncate(text, budget)
        if trunc:
            output += _truncation_note(text, start, total_lines, budget)
        range_label = f"{start}-{end} of {total_lines}"
        return ToolResult(
            ok=True,
            output=(f"<path>{rel}</path>\n<lines>{range_label}</lines>\n<content>\n{output}\n</content>" + _NO_NUMBERS
                    + _read_syntax_note(p, raw, rel)),
            summary=f"{rel} - lines {range_label}",
            truncated=trunc,
            shown=text,
        )

    output, trunc = _truncate(raw, budget)
    if trunc:
        output += _truncation_note(raw, 1, total_lines, budget)
    return ToolResult(
        ok=True,
        output=(f"<path>{rel}</path>\n<lines>{total_lines}</lines>\n<content>\n{output}\n</content>" + _NO_NUMBERS * (total_lines > 100)
                + _read_syntax_note(p, raw, rel)),
        summary=f"{rel} - {total_lines} lines",
        truncated=trunc,
        shown=raw,
    )


def _read_syntax_note(path: Path, raw: str, rel: Optional[Path] = None) -> str:
    """For a ``.py`` *path* whose whole text *raw* does not parse: the syntax
    check and its failing-lines note (*rel* as for ``_failing_lines_note``), to
    follow a read of the file; "" otherwise."""
    if path.suffix.lower() != ".py":
        return ""
    text = _EOL_RE.sub("\n", raw)
    judge = current_python_judge(path=path)
    warn = _verify_syntax(path, text)
    if not judge.refuses and not warn:
        note = python_fallback_note(path, text, judge)
        return f"\n[syntax check] {note}" if note else ""
    if not warn:
        return ""
    return f"\n[syntax check] {path.name} does not parse: {warn}" + _failing_lines_note(path, text, rel)


# The notes of the writes the running tool made in place (not in one step).
_write_notes: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "coder_write_notes", default=None)


def replace_file(path: Path, data: bytes) -> Optional[str]:
    """:func:`localm.storekit.replace_file`; a write it had to make in place is
    noted for :func:`_reports_in_place_writes`."""
    note = _storekit.replace_file(path, data)
    notes = _write_notes.get()
    if note and notes is not None:
        notes.append(note)
    return note


def _reports_in_place_writes(tool: Callable) -> Callable:
    """*tool* that adds a line to its result for each file it had to write in
    place (not in one step), so the model and the user know a failure part way
    could have left that file incomplete."""
    @functools.wraps(tool)
    def run(*args, **kwargs):
        notes: list = []
        token = _write_notes.set(notes)
        try:
            result = tool(*args, **kwargs)
        finally:
            _write_notes.reset(token)
        if notes and isinstance(result, ToolResult):
            result = result.noted("\n[not atomic] " + as_told(" ".join(dict.fromkeys(notes))))
        return result
    return run


def _not_text(rel) -> str:
    """The refusal of a change to a file that is no text (``textfile.load``)."""
    return f"{rel} is not a text file (it holds NUL bytes or broken UTF-16), so it is not changed"


def _written_bytes(content: str, like: Optional[textfile.TextFile] = None) -> bytes:
    """The bytes ``tool_write_file`` writes for *content*. A new file (*like* is
    None) is UTF-8 with each newline written as ``os.linesep``. An existing file
    keeps its encoding, its byte order mark and the line endings of its lines."""
    if like is None:
        return content.replace("\n", os.linesep).encode("utf-8")
    if like.bom:
        content = content.removeprefix("\ufeff")
    return textfile.encode(like, _keeping_eol(like.text, content, os.linesep))


def _bytes_or_none(p: Path) -> Optional[bytes]:
    """The bytes of the file *p*, or None when it cannot be read."""
    try:
        return p.read_bytes()
    except OSError:
        return None


# A rewrite is "much shorter" when the non-blank characters it takes away are at
# least this many and at least this share of the file's.
_SHRINK_MIN_CHARS = 600
_SHRINK_MIN_SHARE = 0.25
# Unseen lines counted before the search stops.
_UNSEEN_COUNT_LIMIT = 200
_UNSEEN_EXAMPLES = 3


def _solid_chars(text: str) -> int:
    return len("".join(text.split()))


def _unseen_lost_lines(before: str, content: str, context: list) -> list:
    """``(line number, text)`` for each line of *before* that *content* no longer
    holds and that no text of *context* holds, at most ``_UNSEEN_COUNT_LIMIT``.
    A line counts as held as it is, JSON-escaped or with its frame markers
    neutralised; leading and trailing blanks are ignored."""
    kept = {line.strip() for line in content.split("\n")}
    lines = {line.strip() for text in context for line in text.split("\n")}
    joined = None
    found = []
    for number, raw in enumerate(before.split("\n"), 1):
        line = raw.strip().lstrip("﻿")
        if not line or line in kept or line in lines:
            continue
        if joined is None:
            joined = "\n".join(context)
        if (line in joined or json.dumps(line, ensure_ascii=False)[1:-1] in joined
                or json.dumps(line)[1:-1] in joined or neutralise(line) in joined):
            continue
        found.append((number, line))
        if len(found) >= _UNSEEN_COUNT_LIMIT:
            break
    return found


def flag_is_set(value) -> bool:
    """True for a tool argument that says yes: True, or the text true, yes or 1."""
    return value is True or str(value).strip().lower() in ("true", "yes", "1")


def overwrite_loss_refusal(rel, before: str, content: str, context: list,
                           allow_shrink: bool) -> Optional[str]:
    """Why a ``write_file`` that replaces *before* with *content* is refused, or
    None when it may run. *context* holds the texts the model's context has.

    Refused when the write takes away a line no text of *context* holds, and,
    unless *allow_shrink* is set, when it takes away at least
    ``_SHRINK_MIN_CHARS`` non-blank characters and ``_SHRINK_MIN_SHARE`` of the
    file's."""
    unseen = _unseen_lost_lines(before, content, context)
    if unseen:
        count = (f"at least {len(unseen)}" if len(unseen) >= _UNSEEN_COUNT_LIMIT
                 else str(len(unseen)))
        examples = "; ".join(f"line {n}: {_quote_line(line)}"
                             for n, line in unseen[:_UNSEEN_EXAMPLES])
        return (f"write_file was NOT run and {rel} is unchanged. Your content leaves "
                f"out {count} line(s) of the file that are not in your context "
                f"({examples}), so they would be lost without you having seen them. "
                "To change part of the file, use edit_file. To replace all of it, "
                "first read every line of it (read_file with offset and limit), then "
                "send the write again.")
    had, now = _solid_chars(before), _solid_chars(content)
    removed = had - now
    if (not allow_shrink and removed >= _SHRINK_MIN_CHARS
            and removed >= had * _SHRINK_MIN_SHARE):
        return (f"write_file was NOT run and {rel} is unchanged. Your content is much "
                f"shorter than the file: {_line_count(content)} lines for a file of "
                f"{_line_count(before)} lines. If you left parts out to make it fit a "
                "reply, do not: change the file with edit_file instead. Only if you "
                "mean to remove that much, send the same write_file call with "
                "allow_shrink set to true.")
    return None


def _plan_write(cwd: Path, path: str, content: str):
    """``(p, existed, before, rel, data)`` for a ``write_file`` call, or the error it
    answers with. Writes nothing."""
    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return str(e)
    existed = p.exists()
    rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
    old = _bytes_or_none(p) if existed else None
    if old is None and p.is_file():
        return f"write_file was NOT run: {rel} could not be read, so what it would replace is not known."
    like = None if old is None else textfile.load(old)
    if old is not None and like is None:
        return f"write_file was NOT run: {_not_text(rel)}."
    before = "" if like is None else textfile.line_feeds(like.text)
    broken = _refusal_reason(p, before if existed else None, content, whole=True)
    if broken:
        return _write_refusal(rel, existed, broken, content)
    unfit = like and textfile.unwritable(like, content.removeprefix("\ufeff") if like.bom else content)
    if unfit:
        return f"write_file was NOT run and {rel} is unchanged: it would hold {unfit}."
    data = _written_bytes(content, like)
    if existed and data == old:
        return f"{rel} already holds exactly this content: nothing changed"
    return p, existed, before, rel, data


def write_call_refusal(cwd: Path, args: dict) -> Optional[str]:
    """Why a ``write_file`` call is certain to be refused, in the words the
    tool itself would answer with, or None when it can run. Writes nothing
    (``edit_call_refusal``)."""
    path, content = args.get("path"), args.get("content")
    if not isinstance(path, str) or not isinstance(content, str):
        return None
    plan = _plan_write(cwd, path, content)
    return plan if isinstance(plan, str) else None


@_reports_in_place_writes
def tool_write_file(cwd: Path, path: str, content: str,
                    allow_shrink: bool = False, start_line: Optional[int] = None,
                    keep_numbers: bool = False, _restricted: bool = True) -> ToolResult:
    """Write *content* as the whole of *path*. *allow_shrink* and *keep_numbers* are read by the
    session before the call runs (``overwrite_loss_refusal``, ``line_numbers``). A *start_line*
    other than 1 reaches here only when no lines of a cut call are kept for
    *path* (the session joins and drops it otherwise) and is refused."""
    if start_line not in (None, 1):
        return ToolResult.error(
            f"start_line {start_line} continues a write_file that was cut off, but no "
            f"lines of {path} are kept: send the whole file without start_line.")
    plan = _plan_write(cwd, path, content)
    if isinstance(plan, str):
        return ToolResult.error(plan)
    p, existed, before, rel, data = plan
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        replace_file(p, data)
    except Exception as e:
        return ToolResult.error(f"{rel} was not written: {e}")
    verb = "updated" if existed else "created"
    lines = _line_count(content)
    result = ToolResult.success(
        f"{verb} {rel} ({lines} lines)",
        summary=f"{verb} {rel} ({lines} lines)",
        shown="",
    )
    warn = _syntax_warning(p, before if existed else None, content, "write", rel)
    if warn:
        broken = f"[syntax check] ERROR - {rel} was written but does not parse: {warn}"
        result = ToolResult.success(
            f"{broken}\n\n{result.output}",
            summary=result.summary + " ⚠ syntax error",
            warnings=(because("syntax_error"),),
            shown=broken,
        )
    else:
        result = _with_diagnostics(result, cwd, {p: before if existed else None}, _restricted)
    changes = [(p, before, content)]
    return _with_test_shrink(_with_cut_notes(result, changes), changes)


# Bounds for the whitespace-tolerant edit fallback below.
_WS_FALLBACK_MAX_TOKENS = 400
_WS_FALLBACK_MAX_TEXT = 512 * 1024


# --------------------------------------------------------------------------- #
#  Model-supplied regex: the one place the PATTERN is attacker-controlled       #
# --------------------------------------------------------------------------- #
# grep and search_replace run a pattern supplied by the model. Matching is
# bounded by a per-match timeout and by line and file size caps, and runs on
# the interruptible regex engine rather than stdlib re.
_MODEL_REGEX_TIMEOUT = 2.0          # seconds per individual match operation
_MODEL_REGEX_MAX_LINE = 64 * 1024   # a single line longer than this is not searched


def _compile_model_pattern(pattern: str, flags):
    """Compile an attacker-supplied pattern on the interruptible engine.

    NO fallback to stdlib ``re`` when ``regex`` is missing: a fallback would
    silently restore the unbounded path while every caller carried on believing
    it was bounded - a safety step that fails and reports success. If the engine
    is absent the tool refuses and says why, which is recoverable; a silent
    downgrade is not.

    ``regex`` is a DECLARED core dependency for this reason. Carried only
    transitively (via `transformers` under optional-dependencies) it would be
    missing from a base install, so this guard would be absent exactly where
    nobody is looking.
    """
    try:
        import regex
    except ImportError as exc:      # pragma: no cover - declared dependency
        raise _ModelRegexUnavailable(
            "the 'regex' package is required to run a model-supplied pattern "
            "safely (it is what makes a runaway match interruptible) and it is "
            f"not installed: {exc}. Install localm's dependencies; this tool "
            "will not fall back to an unbounded engine."
        ) from exc
    try:
        return regex.compile(pattern, flags)
    except Exception as exc:
        raise _ModelRegexInvalid(str(exc)) from exc


class _ModelRegexUnavailable(RuntimeError):
    """The interruptible engine is missing, so the pattern will not be run."""


class _ModelRegexInvalid(ValueError):
    """The model supplied a pattern the engine could not compile."""


class _ModelRegexTooSlow(RuntimeError):
    """A model-supplied pattern exceeded its per-match time budget."""


class _ModelRegexTooExpensive(RuntimeError):
    """A model-supplied pattern exhausted memory while matching."""


def _model_regex_flags(ignore_case: bool = False):
    """Translate our flag intent into the `regex` engine's flags."""
    import regex
    flags = regex.MULTILINE
    if ignore_case:
        flags |= regex.IGNORECASE
    return flags


def _run_model_regex(op, *args, **kwargs):
    """Run one match operation under the time budget, or raise
    _ModelRegexTooSlow / _ModelRegexTooExpensive.

    The budget is PER OPERATION, so a glob of many files cannot each burn it
    silently - the caps below bound how much text is offered in the first place,
    and the first file to exceed the budget aborts the whole call rather than
    letting the cost accumulate one file at a time.
    """
    import regex
    try:
        return op(*args, timeout=_MODEL_REGEX_TIMEOUT, **kwargs)
    except regex.error as exc:
        raise _ModelRegexInvalid(str(exc)) from exc
    except TimeoutError as exc:
        raise _ModelRegexTooSlow(
            f"the search pattern took longer than {_MODEL_REGEX_TIMEOUT:g}s on a "
            "single file and was stopped. Patterns with a nested quantifier "
            r"(for example `(\s*)*` or `(a|a)*`) can cost time that doubles with "
            "every extra character of input. Simplify the pattern - a plain "
            "substring or a single quantifier is usually what was meant."
        ) from exc
    except MemoryError as exc:
        # Memory exhaustion rather than a time-budget overrun, so it raises its own
        # exception type. Both are facts about the pattern and both call sites catch
        # them together.
        raise _ModelRegexTooExpensive(
            "the search pattern exhausted memory while matching a single file "
            "and was stopped. Patterns with nested or recursive quantifiers "
            r"(for example `(?:a(?R)?b){e<=1}` or `(\s*)*`) can allocate "
            "unbounded backtracking state as well as unbounded time. Simplify "
            "the pattern - a plain substring or a single quantifier is usually "
            "what was meant."
        ) from exc


def _resolve_edit(text: str, old: str):
    """Find the single region of `text` an edit should replace.

    Returns ``(start, end, exact_count, tolerant)`` or ``None``:
      - ``start, end``: the slice of ``text`` to replace with ``new``.
      - ``exact_count``: how many EXACT occurrences of ``old`` exist (for the
        "N more unchanged" note); 1 for a whitespace-tolerant match.
      - ``tolerant``: True when the exact match missed and a whitespace-tolerant
        match was used instead (so the caller can say so, not hide it).

    An exact substring match is tried first and always wins. Only on an exact
    miss does it retry with a whitespace-tolerant match: every run of whitespace
    in ``old`` is allowed to match any run of whitespace in the file, so a
    snippet the model reconstructed with a different indentation or a collapsed
    line wrap still lands. That fallback is accepted ONLY when it matches
    exactly one region - never guess between several candidates - so it can
    widen what matches but can never change WHICH of two ambiguous regions is
    edited.
    """
    idx = text.find(old)
    if idx != -1:
        return idx, idx + len(old), text.count(old), False
    # Whitespace-tolerant fallback. Tokens (the non-whitespace runs) must still
    # match literally and in order; only the whitespace between them is relaxed.
    stripped = old.strip()
    if not stripped:
        return None
    tokens = re.split(r"\s+", stripped)
    # This search is O(len(text) x len(pattern)), so oversized inputs are declined
    # here and reported as no unique match. The exact-match path above is linear
    # and unaffected.
    if len(tokens) > _WS_FALLBACK_MAX_TOKENS or len(text) > _WS_FALLBACK_MAX_TEXT:
        return None
    pattern = r"\s+".join(re.escape(tok) for tok in tokens)
    matches = list(re.finditer(pattern, text))
    if len(matches) == 1:
        start, end = _widen_tolerant_span(text, old, matches[0].start(), matches[0].end())
        return start, end, 1, True
    return None


def _widen_tolerant_span(text: str, old: str, start: int, end: int) -> tuple[int, int]:
    """The span a whitespace-tolerant match means, given the tokens' span.

    The match covers only the tokens, but *old* also carried the whitespace
    around them and the replacement carries its own. When *old* began with
    indentation (spaces or tabs after a line start), the span starts at the
    line start, so the replacement's indentation replaces the file's instead of
    stacking on it. When *old* began with a line break, the span takes in the
    file's whitespace back to that break. When *old* ended with a line break,
    the span takes in the file's trailing blanks and that one line break. A
    snippet that began or ended mid-line keeps the tokens' span."""
    lead = old[:len(old) - len(old.lstrip())]
    if lead:
        line_start = text.rfind("\n", 0, start) + 1
        indent = text[line_start:start]
        if indent.strip(" \t") == "":
            if "\n" in lead:
                # old began with a line break: back up to the break before it.
                if line_start > 0:
                    start = line_start - 1
                else:
                    start = line_start
            else:
                start = line_start
    trail = old[len(old.rstrip()):]
    if "\n" in trail:
        nl = text.find("\n", end)
        if nl != -1 and text[end:nl].strip(" \t") == "":
            end = nl + 1
    return start, end


_EOL_RE = re.compile(r"\r\n|\r|\n")


def _split_keep_eol(text: str) -> list[tuple[str, str]]:
    """*text* as ``(line, ending)`` pairs; ending is ``"\\r\\n"``, ``"\\r"``,
    ``"\\n"`` or ``""`` for a last line without one."""
    out: list[tuple[str, str]] = []
    pos = 0
    for m in _EOL_RE.finditer(text):
        out.append((text[pos:m.start()], m.group()))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], ""))
    return out


def _keeping_eol(before_raw: str, new_text: str, default: str = "\n") -> str:
    """*new_text* (LF line endings) with the line endings of *before_raw*: an
    unchanged line and a line that replaces one keep that line's ending, an added
    line takes the file's most common one, *default* when the file has none."""
    old = _split_keep_eol(before_raw)
    new = _split_keep_eol(new_text)
    count = collections.Counter(e for _, e in old if e)
    if count["\r\n"] > max(count["\n"], count["\r"]):
        dominant = "\r\n"
    elif count["\r"] > count["\n"]:
        dominant = "\r"
    else:
        dominant = "\n" if count else default
    sm = difflib.SequenceMatcher(
        None, [(line, bool(e)) for line, e in old],
        [(line, bool(e)) for line, e in new], autojunk=False)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.extend(line + end for line, end in old[i1:i2])
            continue
        for k, (line, end) in enumerate(new[j1:j2]):
            if end:
                end = old[i1 + k][1] if i1 + k < i2 and old[i1 + k][1] else dominant
            parts.append(line + end)
    return "".join(parts)


def _write_keeping_eol(p: Path, like: textfile.TextFile, new_text: str) -> None:
    """Write *new_text* (LF line endings) to *p* in the encoding, with the byte
    order mark and the line endings of *like*, the file as it was read."""
    replace_file(p, textfile.encode(like, _keeping_eol(like.text, new_text)))


def _reindented(text: str, start: int, new: str) -> Optional[str]:
    """*new* with every non-blank line after its first prefixed by the
    indentation of the line *start* falls on, when *start* sits right after
    that line's indentation; None when that does not apply (no indentation
    before *start*, other text before it on the line, or a one-line *new*)."""
    line_start = text.rfind("\n", 0, start) + 1
    indent = text[line_start:start]
    if not indent or indent.strip() or "\n" not in new:
        return None
    first, *rest = new.split("\n")
    return "\n".join([first] + [indent + line if line.strip() else line for line in rest])


def _numbered_region(text: str, first_line: int, last_line: int) -> str:
    """Lines *first_line*..*last_line* (1-based, clamped) of *text*, numbered."""
    lines = text.split("\n")
    lo, hi = max(1, first_line), min(len(lines), last_line)
    return quoted("\n".join(f"{n:4d}: {lines[n - 1]}" for n in range(lo, hi + 1)))


def _cut_off(p: Path, text: str) -> Optional[str]:
    """What is still open where *text*, the contents of *p*, ends (an unclosed
    bracket, brace or string, an open block comment), else None. None as well
    for a file type whose brackets cannot be read."""
    return unclosed_end(p, text)


_END_OF_INPUT_MARKERS = ("was never closed", "unterminated", "unexpected eof",
                         "end of document", "end of file")


def _syntax_cut_off(p: Path, text: str) -> Optional[str]:
    """The parse error of the ``.py`` or ``.toml`` file *p* holding *text* when
    it is an end-of-input error (an open bracket or string, an unexpected end,
    a block header with no body), else None. Any other syntax error is None."""
    warn = _verify_syntax(p, text)
    if not warn:
        return None
    low = warn.lower()
    if any(m in low for m in _END_OF_INPUT_MARKERS):
        return warn
    if "expected an indented block" in low and text.rstrip().endswith(":"):
        return warn
    return None


_WRAPPER_CLOSE_RE = re.compile(r"^[ \t]*</content>?[ \t]*$", re.MULTILINE)
_WRAPPER_OPEN_RE = re.compile(r"^[ \t]*<content\b[^>]*>", re.MULTILINE)
_WRAPPER_HEAD_RE = re.compile(
    r"^[ \t]*<path>[^<\n]*</path>[ \t]*\n[ \t]*<(?:lines|cells)>", re.MULTILINE)


def _wrapper_tag_leak(before: str, after: str) -> Optional[str]:
    """The reason a change from *before* to *after* is refused when it adds
    read_file's own wrapper to a file: a ``</content>`` line (or the cut
    ``</content``) that ends the text and closes no ``<content ...>`` opener, or
    a ``<path>`` line followed by a ``<lines>`` or ``<cells>`` line. Markup that
    merely uses the same element name is not refused. None otherwise."""
    closes = len(_WRAPPER_CLOSE_RE.findall(after))
    opens = len(_WRAPPER_OPEN_RE.findall(after))
    ending = list(_WRAPPER_CLOSE_RE.finditer(after))[-1:] if closes else []
    if (ending and closes > opens and closes > len(_WRAPPER_CLOSE_RE.findall(before))
            and not after[ending[0].end():].strip()):
        match = ending[0]
        line = after.count("\n", 0, match.start()) + 1
        return f"stray read_file wrapper tag {quoted(f'`{match.group(0).strip()}`')} on line {line}"
    head = _WRAPPER_HEAD_RE.search(after)
    if head and len(_WRAPPER_HEAD_RE.findall(after)) > len(_WRAPPER_HEAD_RE.findall(before)):
        line = after.count("\n", 0, head.start()) + 1
        return f"stray read_file wrapper tag `<path>` header on line {line}"
    return None


def _refusal_reason(p: Path, before: Optional[str], after: str,
                    syntax: bool = True, whole: bool = False) -> Optional[str]:
    """Why a change of *p* from *before* (None for a new file) to *after* is
    refused, else None. A ``.py`` or ``.toml`` file that parsed before and does
    not now (when *syntax* is set; with *whole*, a whole-file write, only an
    end-of-input error counts), or a file whose text ends cut off where it did
    not before. A file that was already broken or cut off is not judged."""
    if before is not None and not before.strip():
        before = None
    try:
        after.encode("utf-8")
    except UnicodeEncodeError as e:
        return (f"character that cannot be written (U+{ord(after[e.start]):04X}, "
                "half of a pair that was cut apart)")
    leaked = _wrapper_tag_leak(before or "", after)
    if leaked:
        return leaked
    if syntax and p.suffix.lower() in (".py", ".toml"):
        if whole:
            warn = _syntax_cut_off(p, after)
            if warn and (before is None or _syntax_cut_off(p, before) is None):
                return warn
        else:
            warn = _verify_syntax(p, after)
            if warn and (before is None or _verify_syntax(p, before) is None):
                return warn
    cut = _cut_off(p, after)
    if cut and (before is None or _cut_off(p, before) is None):
        return f"cut-off ending ({cut})"
    return None


def _broken_by_edit(p: Path, before: str, after: str) -> Optional[str]:
    """The reason an edit of *p* from *before* to *after* is refused: a syntax
    error in a ``.py`` or ``.toml`` file that parsed before, or an ending cut
    off in a file that was not cut off before. None otherwise."""
    return _refusal_reason(p, before, after)


def _with_cut_notes(result: ToolResult, changes: list) -> ToolResult:
    """*result* with a note for each ``(path, before, after)`` in *changes*
    whose text ended cut off both before and after the change (such a change is
    allowed, not refused)."""
    notes = []
    for path, before, after in changes:
        if before is None or not before.strip():
            continue
        cut = _cut_off(path, after)
        if cut and _cut_off(path, before):
            notes.append(f"[cut off] {path.name} already ended cut off before this "
                         f"change ({cut}), so the change was not refused.")
    if not notes:
        return result
    return result.noted("\n\n" + "\n".join(notes), "file was already cut off",
                        because("cut_off"))


_INDENT_ERROR_MARKERS = ("unexpected indent", "expected an indented block",
                         "unindent does not match", "inconsistent use of tabs",
                         "indentationerror", "taberror")

# What to do about a parser message whose cure is certain, by a lower-case piece
# of the message.
_KNOWN_FIXES = (
    ("parameter without a default follows parameter with a default",
     "Put the parameters without a default before those with one, "
     "e.g. `def f(a, b=1)`."),
    ("non-default argument follows default argument",
     "Put the parameters without a default before those with one, "
     "e.g. `def f(a, b=1)`."),
    ("positional argument follows keyword argument",
     "Put the positional arguments before the keyword arguments, "
     "e.g. `f(1, x=2)`."),
)

_ERROR_LINE_RE = re.compile(r"\bline (\d+)")

# The words each refusing site uses for the text it asks the model to correct.
_ADVICE_SUBJECTS = {"edit": "`new`", "edits": "each `new`",
                    "patch": "the added lines", "write": "the content"}


# Pieces of a tool call that a model writes into the text it is sending: a
# call tag, a channel tag, or a JSON string's closing quote and braces.
_CALL_MARKUP_RE = re.compile(
    r"<\|?/?(?:tool_call|tool_response|tool_result)\|?>|<tool_call\|>|\[/?tool_call\]"
    r"|<channel\|>|<\|channel>")
_JSON_CLOSE_END_RE = re.compile(r'\\?"\s*\}{1,3}\s*$')


def _shorten_tail(line: str, width: int = 160) -> str:
    """*line* cut to its last *width* characters, marked with ``...``."""
    return line if len(line) <= width else "..." + line[-width:]


def _quote_line(line: str) -> str:
    """*line* of a file or of the call's text as a message quotes it: cut to its
    end (``_shorten_tail``), in backticks (``said_paths.quoted``)."""
    return quoted(f"`{_shorten_tail(line)}`")


def _call_markup_tail(text: str) -> str:
    """The last line of *text* when it shows the model's tool call ending in
    the text (a call tag within its last three lines, or a closing quote and
    braces that close no string of that line), else ``""``. It is the last
    line, shortened, that is returned."""
    lines = [ln.strip() for ln in text.rstrip().split("\n")[-3:] if ln.strip()]
    if not lines:
        return ""
    last = lines[-1]
    if any(_CALL_MARKUP_RE.search(ln) for ln in lines):
        return _shorten_tail(last)
    if _JSON_CLOSE_END_RE.search(last) and last.count('"') % 2 == 1:
        return _shorten_tail(last)
    return ""


_ONE_CALL_ADVICE = (
    "A change that spans two places (a block opened in one and closed in another) "
    "goes in ONE edit_files call (one entry per place) or ONE patch_file call "
    "(one hunk per place): each call is checked on its own, so the first place "
    "alone always leaves the file unparsable. For example: "
    '{"name": "edit_files", "args": {"edits": ['
    '{"path": "app.py", "old": "    data = load()\\n", "new": "    try:\\n        data = load()\\n"}, '
    '{"path": "app.py", "old": "    return data\\n", '
    '"new": "    finally:\\n        close()\\n    return data\\n"}]}}')

_CLAUSE_RE = re.compile(r"(finally|except|else|elif)\b")
_CLAUSE_OPENERS = {"finally": ("try",), "except": ("try",), "elif": ("if", "elif"),
                   "else": ("if", "elif", "for", "while", "try")}
_BRACKET_PAIRS = {")": "(", "]": "[", "}": "{"}


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def _nearest_opener(lines: list[str], number: int, words: tuple[str, ...]) -> int:
    """The 1-based number of the nearest line above line *number* that opens a
    block with one of *words* (``try:``, ``if x:``), or 0."""
    for index in range(number - 2, -1, -1):
        head = re.match(r"\s*(\w+)\b", lines[index])
        if head and head.group(1) in words and lines[index].rstrip().endswith(":"):
            return index + 1
    return 0


def _unpaired_advice(low: str, number: int, lines: list[str]) -> str:
    """What names the missing half of an unpaired clause or bracket at line
    *number* (1-based) of *lines*, for the parser message *low*, or ""."""
    line = lines[number - 1]
    text = line.strip()
    clause = _CLAUSE_RE.match(text)
    if clause and "invalid syntax" in low:
        word = clause.group(1)
        openers = _CLAUSE_OPENERS[word]
        opener = " or ".join(f"`{w}`" for w in openers)
        near = _nearest_opener(lines, number, openers)
        if near and _indent_of(lines[near - 1]) != _indent_of(line):
            return (f"`{word}` has no {opener} block open at its indentation "
                    f"({_indent_of(line)}): the nearest one above is {quoted(f'`{lines[near - 1].strip()}`')} "
                    f"on line {near}, at indentation {_indent_of(lines[near - 1])}. "
                    f"A `{word}` must start at the same indentation as that opener.")
        return (f"`{word}` closes a block that is not open here: no {opener} line "
                "before it opens one. The opener is missing, probably because it lies "
                "outside the text you replaced or your change removed it.")
    if "expected 'except' or 'finally' block" in low:
        near = _nearest_opener(lines, number, ("try",))
        where = (f"The `try:` on line {near} ({quoted(f'`{lines[near - 1].strip()}`')})" if near
                 else "The `try:` above")
        return (f"{where} has no `except` or `finally` after its body: the closing "
                "clause is missing, probably because it lies outside the text you replaced.")
    bracket = re.search(r"unmatched '(.)'", low)
    if bracket:
        close = bracket.group(1)
        return (f"The closing `{close}` has no opening `{_BRACKET_PAIRS.get(close, '?')}` "
                "before it: the opener is missing, probably because it lies outside the "
                "text you replaced or your change removed it.")
    mismatch = re.search(r"closing \w+ '(.)' does not match opening \w+ '(.)'", low)
    if mismatch:
        return (f"The closing `{mismatch.group(1)}` closes a `{mismatch.group(2)}`: the "
                f"opener that matches `{mismatch.group(1)}` is missing or misplaced.")
    return ""


def _refusal_advice(reason: str, text: str, site: str) -> str:
    """What to tell the model to fix after a change was refused, chosen by the
    error in *reason* (a :func:`_refusal_reason` text) and not by a fixed
    guess. *text* is the file as the change would have left it, *site* one of
    ``edit``, ``edits``, ``patch`` or ``write``.

    An indentation error gets the indentation advice, an unclosed bracket or
    string the closing advice (for ``write`` with the JSON escaping of the
    ``content`` string), any other error the line it is on and, where the cure
    is certain, the cure. Nothing is said about indentation or brackets for an
    error that is about neither."""
    low = reason.lower()
    if "read_file wrapper tag" in low:
        return ("read_file shows a file inside `<path>`, `<lines>` and `<content>` tags; "
                "they belong to its answer and are not part of the file. Send only "
                "the file's own lines, without those tags.")
    subject = _ADVICE_SUBJECTS[site]
    tip = (" Make a change that spans several lines (a new block and its body) "
           "in one edit." if site == "edit" else "")
    resend = " Send the whole file again." if site == "write" else ""
    if low.startswith("cut-off ending") or any(m in low for m in _END_OF_INPUT_MARKERS):
        if site == "write":
            leaked = _call_markup_tail(text)
            if leaked:
                return (
                    f"The end of your content contains {quoted(f'`{leaked}`')}, which is not "
                    "part of the file: it is the end of your tool call (a closing "
                    "tag, quote or braces) written into the content, so the "
                    "`content` string did not end where you meant it to. Send the "
                    "whole file again, ending at its real last line without it, and "
                    'close the `content` string with a plain `"` after that line.')
            last = next((ln.strip() for ln in reversed(text.split("\n")) if ln.strip()), "")
            where = f" Your content ends with {_quote_line(last)}." if last else ""
            return (
                "The content stopped early: inside the JSON `content` string a "
                'double quote must be written as \\" and a backslash as \\\\, '
                "because an unescaped quote ends the string there." + where
                + " Send the whole file again, complete, with every bracket, "
                "brace and string closed.")
        return ("Check that every bracket, brace and string you open is closed."
                + tip)
    if any(m in low for m in _INDENT_ERROR_MARKERS):
        return (f"Check the indentation of {subject} against the lines around it."
                + tip + resend)
    parts = []
    m = _ERROR_LINE_RE.search(reason)
    if m:
        number = int(m.group(1))
        lines = text.split("\n")
        if 1 <= number <= len(lines):
            parts.append(f"The error is on line {number}: {quoted(f'`{lines[number - 1].strip()}`')}.")
            unpaired = _unpaired_advice(low, number, lines)
            if unpaired:
                parts.append(unpaired)
                if site != "write":
                    parts.append(_ONE_CALL_ADVICE)
                return " ".join(parts) + resend
    for marker, fix in _KNOWN_FIXES:
        if marker in low:
            parts.append(fix)
            break
    else:
        parts.append("Correct that error in the text you send.")
    return " ".join(parts) + resend


def syntax_problem(path: Path, text: str) -> str:
    """What is wrong with *text*, the contents of *path*, in a few words for the
    model, or "" when it parses (``_verify_syntax``): the parser's message, the
    line it names with that line's text, and, for an error whose cure is known,
    the cure. Unlike :func:`_refusal_advice` it speaks of the file as it is, not
    of a change that was refused."""
    warn = _verify_syntax(path, text)
    if not warn:
        return ""
    parts = [f"It does not parse: {warn}."]
    m = _ERROR_LINE_RE.search(warn)
    lines = text.split("\n")
    if m and 1 <= int(m.group(1)) <= len(lines):
        number = int(m.group(1))
        parts.append(f"Line {number} reads: {_quote_line(lines[number - 1].strip())}.")
    low = warn.lower()
    if any(marker in low for marker in _INDENT_ERROR_MARKERS):
        parts.append("Check that line's indentation against the lines around it.")
    elif any(marker in low for marker in _END_OF_INPUT_MARKERS):
        parts.append("Check that every bracket, brace and string opened before it is closed.")
    else:
        parts.extend(next(([fix] for marker, fix in _KNOWN_FIXES if marker in low), []))
    return " ".join(parts)


def _write_refusal(rel, existed: bool, reason: str, content: str = "") -> str:
    """The error for a write_file call refused because the new content would
    end cut off or break the file's syntax."""
    state = "is unchanged" if existed else "was not created"
    return (
        f"write_file NOT applied - {rel} {state}: the content would have a "
        f"{reason}. " + _refusal_advice(reason, content, "write")
        + f" Nothing was written: {rel} " + ("still has its old content."
                                             if existed else "does not exist."))


_HEADER_LINE_RE = re.compile(r"^(\s*)(?:async\s+def|def|class)\s+\w.*:\s*(?:#.*)?$")
_ERROR_CONTEXT_BEFORE = 3
_ERROR_CONTEXT_AFTER = 2
_TRIPLE_QUOTES = ('"' * 3, "'" * 3)


def _quote_causes(new: str) -> list[str]:
    """Notes on quotes in the text *new* that open a string and never close
    it: an odd number of triple quotes, and the first line outside a
    triple-quoted string with an odd number of double quotes (a line that holds
    a single quote is not judged)."""
    notes = []
    for quote in _TRIPLE_QUOTES:
        count = new.count(quote)
        if count % 2:
            notes.append(
                f"your text has {count} `{quote}` (an odd number): a triple-quoted "
                "string is opened and not closed. An empty string is two quotes, "
                "not three.")
    in_triple = False
    for text in new.split("\n"):
        triples = sum(text.count(q) for q in _TRIPLE_QUOTES)
        if triples:
            in_triple = in_triple != bool(triples % 2)
            continue
        if in_triple or "'" in text:
            continue
        if text.replace('\\"', "").count('"') % 2:
            notes.append("this line has an odd number of double quotes: "
                         f"{_quote_line(text.strip())}.")
            break
    return notes


def _header_body_cause(old: str, after: str, start: int, new: str) -> str:
    """A note when *old* was only a ``def`` or ``class`` header line, *new* is
    longer, and the line right after *new* in *after* is indented deeper than
    that header: the header's old body was not in *old* and still follows
    *new*. Else ``""``."""
    old_lines = old.strip("\n").split("\n")
    header = _HEADER_LINE_RE.match(old_lines[0]) if old_lines else None
    if len(old_lines) != 1 or not header or "\n" not in new.strip("\n"):
        return ""
    following = after[start + len(new):].lstrip("\n").split("\n", 1)[0]
    if not following.strip() or len(following) - len(following.lstrip()) <= len(header.group(1)):
        return ""
    return (f"`old` was only the header line {quoted(f'`{old_lines[0].strip()}`')}; the lines under "
            f"it (the old body, reading {_quote_line(following.strip())} right "
            "after your text) were not part of `old`, so they stay below your `new`. "
            "Put the whole old function or block, header and body, in `old`.")


def _syntax_refusal(rel, warn: str, after: str, start: int, new: str,
                    old: str = "") -> str:
    """The error for an edit refused because it would break the file's syntax:
    the parser's message, the line it reports with its neighbours (also when
    that line lies outside the edited region), the edited region as the edit
    would have left it, and the likely causes visible in *old* and *new* (an
    unclosed quote, a replaced header whose old body remains)."""
    line = after.count("\n", 0, start) + 1
    span = new.count("\n")
    first, last = line - 2, line + span + 2
    lines = after.split("\n")
    text = (f"Edit NOT applied - {rel} is unchanged: the result would have a {warn}. "
            + _refusal_advice(warn, after, "edit"))
    match = _ERROR_LINE_RE.search(warn)
    reported = int(match.group(1)) if match else 0
    if 1 <= reported <= len(lines):
        where = "inside" if first <= reported <= last else "outside"
        text += (f"\nThe parser reports line {reported}, {where} the edited region; "
                 "with the edit applied it would read:\n"
                 + _numbered_region(after, reported - _ERROR_CONTEXT_BEFORE,
                                    reported + _ERROR_CONTEXT_AFTER))
    causes = [] if _quote_causes(old) else _quote_causes(new)
    header = _header_body_cause(old, after, start, new)
    if header:
        causes.append(header)
    if causes:
        text += "\nLikely cause in your edit: " + " ".join(causes)
    return (text
            + "\nThe edited region would have read as below; this text is NOT in the "
              "file:\n" + _numbered_region(after, first, last)
            + f"\n{rel} still has its old text there. A next edit must match the old "
              "text, not the text above.")


# Most lines of an edited region shown after an edit.
_EDITED_REGION_LIMIT = 40
# Most old-by-new line pairs compared line by line to find the changed runs.
_DIFF_CELLS_LIMIT = 250_000
_SEARCH_REPLACE_NOTE_FILES = 5
# Most joined lines named for one file by a search_replace.
_JOINED_LINES_LIMIT = 5


def _joined_lines(rx, replacement: str, text: str,
                  new_text: str) -> Optional[list[tuple[int, str]]]:
    """``(line number, line text)`` in *new_text* of up to ``_JOINED_LINES_LIMIT``
    lines where a match of *rx* in *text* joined two lines: the match spans a
    line break, its replacement holds none, and text of the first line (before
    the break) and of the last line (after it) both stay, on that one line. A
    match whose replacement keeps a line break, or that removes one of the two
    lines' text (a deleted line), joins nothing. Line numbers count every line
    break each earlier replacement added or removed. [] when *text* holds no
    line break; None when the pattern could not be run again within the
    regex budget. Never raises."""
    if "\n" not in text:
        return []
    try:
        matches = _run_model_regex(
            lambda t, timeout: list(rx.finditer(t, timeout=timeout)), text)
    except (_ModelRegexTooSlow, _ModelRegexTooExpensive):
        return None
    new_lines = new_text.split("\n")
    found: list[tuple[int, str]] = []
    shift = 0
    for m in matches:
        matched = m.group(0)
        put = m.expand(replacement)
        number = text.count("\n", 0, m.start()) + 1 + shift
        shift += put.count("\n") - matched.count("\n")
        if "\n" not in matched or "\n" in put:
            continue
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_end = text.find("\n", m.end())
        before = text[line_start:m.start()]
        after = text[m.end():] if line_end < 0 else text[m.end():line_end]
        first, last = matched.split("\n")[0], matched.split("\n")[-1]
        keeps_first = bool(before.strip()) or bool(first.strip() and put.strip())
        keeps_last = bool(after.strip()) or bool(last.strip() and put.strip())
        if (keeps_first and keeps_last and 1 <= number <= len(new_lines)
                and all(n != number for n, _ in found)):
            found.append((number, new_lines[number - 1]))
            if len(found) >= _JOINED_LINES_LIMIT:
                break
    return found


def _joined_lines_note(rel, text: str, new_text: str,
                       joined: Optional[list[tuple[int, str]]]) -> str:
    """The warning that a search_replace joined lines of *rel* (``_joined_lines``),
    the note that this could not be checked when *joined* is None, or "" when
    *joined* is empty."""
    if joined is None:
        return (f"[line breaks] {rel}: not checked for joined lines (the pattern took "
                "too long to run a second time); read the changed lines below.")
    if not joined:
        return ""
    rows = "\n".join(f"  line {n}: {_quote_line(line.strip())}" for n, line in joined)
    return (f"[line breaks] {rel}: this replacement joined lines "
            f"({_line_count(text)} -> {_line_count(new_text)} lines). "
            "These lines now hold text that was on two lines:\n" + rows + "\n"
            "`\\s` and a negated class such as `[^x]` also match a line break. If the "
            "lines were not meant to be joined, put the line breaks back.")


def _changed_runs(old_lines: list[str], new_lines: list[str]) -> list[tuple[int, int]]:
    """``(first, last)`` line numbers in *new_lines* of each run that differs
    from *old_lines* (``last`` is ``first - 1`` for lines only removed). The
    lines both share at the start and at the end are set aside first; the rest
    is matched by ``difflib`` when it holds at most ``_DIFF_CELLS_LIMIT``
    old-by-new line pairs, compared line by line when both hold as many lines,
    and otherwise returned as one run."""
    end = min(len(old_lines), len(new_lines))
    head = 0
    while head < end and old_lines[head] == new_lines[head]:
        head += 1
    tail = 0
    while (tail < end - head
           and old_lines[len(old_lines) - 1 - tail] == new_lines[len(new_lines) - 1 - tail]):
        tail += 1
    old_mid = old_lines[head:len(old_lines) - tail]
    new_mid = new_lines[head:len(new_lines) - tail]
    if not old_mid and not new_mid:
        return []
    if len(old_mid) * len(new_mid) <= _DIFF_CELLS_LIMIT:
        return [(head + j1 + 1, head + j2) for tag, _i1, _i2, j1, j2
                in difflib.SequenceMatcher(None, old_mid, new_mid,
                                           autojunk=False).get_opcodes()
                if tag != "equal"]
    if len(old_mid) == len(new_mid):
        runs: list[tuple[int, int]] = []
        for i, (a, b) in enumerate(zip(old_mid, new_mid, strict=True)):
            if a == b:
                continue
            number = head + i + 1
            if runs and runs[-1][1] == number - 1:
                runs[-1] = (runs[-1][0], number)
            else:
                runs.append((number, number))
        return runs
    return [(head + 1, head + len(new_mid))]


def _changed_lines_note(rel, before: str, after: str) -> str:
    """The lines of *after* that differ from *before* (both ``\\n`` line ends),
    each changed run with one line around it, numbered, as *rel* now reads; at
    most ``_EDITED_REGION_LIMIT`` lines, the rest named by count. "" when no
    line changed."""
    runs = _changed_runs(before.split("\n"), after.split("\n"))
    new_lines = after.split("\n")
    if not runs:
        return ""
    shown: list[str] = []
    left = _EDITED_REGION_LIMIT
    hidden = 0
    for first, last in runs:
        first, last = max(1, first - 1), min(len(new_lines), max(last, first) + 1)
        size = last - first + 1
        if left <= 0:
            hidden += size
            continue
        if size > left:
            hidden += size - left
            last = first + left - 1
        shown.append(_numbered_region(after, first, last))
        left -= last - first + 1
    tail = f"\n  ({hidden} more line(s) of the changed regions not shown)" if hidden else ""
    return (f"{rel} now reads (copy `old` for a next edit from these lines, "
            "not from an earlier read):\n" + "\n  ...\n".join(shown) + tail)


def _plan_edit(p: Path, text: str, old: str, new: str):
    """What an edit_file call replacing *old* with *new* does to *text*, the
    contents of *p* with ``\\n`` line ends. None when *old* matches no single
    region. Otherwise ``(new_text, start, count, tolerant, reindented, broken)``:
    *broken* is the syntax error that makes the tool refuse the edit (then
    *new_text* is the refused result), else None. An edit that would break a
    file that parsed is retried with *new* indented to the line it lands on
    (*reindented*). *old* must not be empty."""
    located = _resolve_edit(text, old)
    if located is None:
        return None
    start, end, count, tolerant = located
    new_text = text[:start] + new + text[end:]
    broken = _broken_by_edit(p, text, new_text)
    reindented = False
    if broken:
        shifted = _reindented(text, start, new)
        shifted_text = text[:start] + shifted + text[end:] if shifted is not None else None
        if shifted_text is not None and _broken_by_edit(p, text, shifted_text) is None:
            new_text, reindented, broken = shifted_text, True, None
    return new_text, start, count, tolerant, reindented, broken


def planned_edit_text(path: Path, text: str, old: str, new: str) -> Optional[str]:
    """The text edit_file leaves *text* (the file at *path*, ``\\n`` line ends)
    as, or None when edit_file refuses the call (empty *old*, no single match,
    or a syntax break). Reads and writes nothing."""
    if not old or old == new:
        return None
    plan = _plan_edit(path, text, old, new)
    if plan is None or plan[5]:
        return None
    return plan[0]


_IDENTICAL_MESSAGE = "old and new are identical: nothing changed"

_EMPTY_OLD_MESSAGE = (
    "`old` is empty - pass the exact text to replace (read the file first and "
    "copy the snippet). To replace the whole file, use write_file."
)


@_reports_in_place_writes
def tool_edit_file(cwd: Path, path: str, old: str, new: str,
                   _restricted: bool = True) -> ToolResult:
    """Replace the first occurrence of `old` with `new` in `path`."""
    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return ToolResult.error(str(e))
    if not p.exists():
        return ToolResult.error(f"File not found: {p}")
    try:
        like = textfile.load(p.read_bytes())
    except Exception as e:
        return ToolResult.error(str(e))
    if like is None:
        return ToolResult.error(_not_text(path))
    text = textfile.line_feeds(like.text)

    # Reject an empty old: the empty string is contained in every string.
    if not old:
        return ToolResult.error(_EMPTY_OLD_MESSAGE)
    if old == new:
        return ToolResult.error(_IDENTICAL_MESSAGE)

    plan = _plan_edit(p, text, old, new)
    if plan is None:
        return ToolResult.error(_edit_miss_message(path, old, text))
    new_text, start, count, tolerant, reindented, broken = plan
    rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
    if broken:
        return ToolResult.error(_syntax_refusal(rel, broken, new_text, start, new, old))
    unfit = textfile.unwritable(like, new_text)
    if unfit:
        return ToolResult.error(f"Edit NOT applied - {rel} is unchanged: it would hold {unfit}.")
    inote = " (`new` re-indented to match the line it replaces)" if reindented else ""
    try:
        _write_keeping_eol(p, like, new_text)
    except Exception as e:
        return ToolResult.error(str(e))

    note = f" ({count - 1} more occurrence(s) unchanged)" if count > 1 else ""
    tnote = " (matched ignoring whitespace differences)" if tolerant else ""
    result = ToolResult.success(
        f"Replaced 1 occurrence in {rel}{note}{tnote}{inote}\n"
        + _changed_lines_note(rel, text, new_text),
        summary=f"edited {rel}{note}",
        shown="",
    )
    warn = _syntax_warning(p, text, new_text, "edit", rel)
    if warn:
        result = result.noted(f"\n\n[syntax check] {warn}", "syntax error",
                              because("syntax_error"))
    else:
        result = _with_diagnostics(result, cwd, {p: text}, _restricted)
    changes = [(p, text, new_text)]
    return _with_test_shrink(_with_cut_notes(result, changes), changes)


def edit_call_refusal(cwd: Path, tool_name: str, args: dict) -> Optional[str]:
    """Why an ``edit_file`` or ``edit_files`` call is certain to be refused, in the
    words the tool itself would answer with, or None when the call can run.

    Writes nothing. It is the check a caller makes BEFORE asking anyone
    to approve the call, so a call that cannot succeed is answered rather than put
    to a person as a decision."""
    if tool_name == "edit_files":
        plan = plan_edit_files(cwd, args.get("edits"))
        return plan if isinstance(plan, str) else None
    if tool_name != "edit_file":
        return None
    path, old, new = args.get("path"), args.get("old"), args.get("new")
    if not isinstance(path, str) or not isinstance(old, str) or not isinstance(new, str):
        return None
    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return str(e)
    if not p.exists():
        return f"File not found: {p}"
    try:
        like = textfile.load(p.read_bytes())
    except Exception as e:
        return str(e)
    if like is None:
        return _not_text(path)
    text = textfile.line_feeds(like.text)
    if not old:
        return _EMPTY_OLD_MESSAGE
    if old == new:
        return _IDENTICAL_MESSAGE
    plan = _plan_edit(p, text, old, new)
    if plan is None:
        return _edit_miss_message(path, old, text)
    unfit = not plan[5] and textfile.unwritable(like, plan[0])
    if unfit:
        rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
        return f"Edit NOT applied - {rel} is unchanged: it would hold {unfit}."
    return None


def _missing_line_note(old: str, text: str) -> str:
    """For an `old` of several lines that is not in *text*: the first of its
    non-blank lines that no line of *text* equals, indentation aside, and the line of
    *text* most like it, numbered; the places of its lines when *text* has all of them,
    but not one after the other; else ""."""
    olds = [ln for ln in old.split("\n") if ln.strip()]
    if len(olds) < 2:
        return ""
    lines = text.split("\n")
    numbers: dict[str, list[int]] = {}
    for n, ln in enumerate(lines, 1):
        numbers.setdefault(ln.strip(), []).append(n)
    places = [numbers.get(wanted.strip(), []) for wanted in olds]
    missing = next((wanted for wanted, at in zip(olds, places, strict=True) if not at), None)
    if missing is None:
        at = [places[0][0]]
        for found in places[1:]:
            at.append(next((n for n in found if n > at[-1]), found[0]))
        if at == list(range(at[0], at[0] + len(at))):
            return ""
        return (f"Each line of `old` is in the file, but not one after the other: they are at lines {', '.join(map(str, at))}. "
                "Put the lines between them into `old` and `new` as well, or make one edit for each place.\n")
    note = f"This line of `old` is not in the file: {_quote_line(missing.strip())}\n"
    near = difflib.get_close_matches(missing, lines, n=1, cutoff=0.6)
    if near:
        number = lines.index(near[0]) + 1
        note += f"The file has, at line {number}: {_quote_line(near[0].strip())}\n"
    return note


def _edit_miss_message(path: str, old: str, text: str) -> str:
    """The 'string not found' error for an exact-string edit, including the
    closest-region hint. Shared by edit_file and edit_files so a miss reads
    the same (and stays as helpful) whichever tool the model reached for."""
    wanted = quoted(textwrap.shorten(repr(old[:120]), width=120))
    nearest = _closest_snippet(text, old)
    hint = f"Closest match in the file:\n{nearest}\n" if nearest else ""
    hint = _missing_line_note(old, text) + hint
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    add = ("To ADD text rather than change it, set `old` to an existing line "
           "next to where it goes and repeat that line in `new` before or after "
           "the added text")
    add += (f" (the file's first line is {quoted(textwrap.shorten(repr(first), width=100))})."
            if first else ".")
    return (
        f"String not found in {path}.\n"
        f"Looking for: {wanted}\n"
        f"{hint}"
        "Hint: `old` must match the file exactly (whitespace and "
        "indentation included) - read the file first and copy the text. "
        f"{add}"
    )


def _restore_snapshots(snapshots: dict, written: list) -> list[str]:
    """Restore each already-written file from its pre-edit bytes.

    Returns the paths that could NOT be restored and differ from those bytes, with the
    reason.
    """
    failures: list[str] = []
    for p in written:
        original = snapshots.get(p)
        if original is None:
            continue
        try:
            replace_file(p, original)
        except Exception as e:
            if _bytes_or_none(p) != original:
                failures.append(f"{p} ({e})")
    return failures


@dataclass
class EditFilesPlan:
    """What an ``edit_files`` call would write, worked out without writing.

    ``targets``: each file once, in first-mention order. ``labels``: each
    target's path as the call first wrote it. ``snapshots``: each target's
    bytes on disk. ``before``: each target's text as read (``\\n`` line ends).
    ``after``: each target's text once every edit to it is applied.
    ``n_edits``: how many edits the call holds."""
    targets: list[Path]
    labels: dict[Path, str]
    snapshots: dict[Path, bytes]
    before: dict[Path, str]
    after: dict[Path, str]
    n_edits: int


_NO_FILE_CHANGED = "NOT applied - no file was changed: "
_EXPLAINED_EDITS = 3     # how many edits that do not fit are explained in full


def _edits_refused(problems: list[tuple[str, str]], total: int, unchecked: Iterable[str] = ()) -> str:
    """The error of an ``edit_files`` call of *total* edits that changed nothing.
    *problems* are the edits that do not fit, each with the reason; *unchecked* names
    edits behind one of them in the same file."""
    texts = [f"{label}: {why}" if label else why for label, why in problems]
    first, _nl, details = texts[0].partition("\n")
    lines = [f"Edits {_NO_FILE_CHANGED}{first}"]
    if total > 1:
        which = ", ".join(label for label, _why in problems if label) or "what does not fit"
        lines.append(f"None of the {total} edits was made. Correct {which}, then send all {total} again, "
                     "also the ones that fit.")
    if unchecked:
        lines.append(f"Not checked, behind an edit of the same file that does not fit: {', '.join(unchecked)}.")
    return "\n".join([*lines, *([details] if details else []), *texts[1:_EXPLAINED_EDITS],
                      *(text.partition("\n")[0] for text in texts[_EXPLAINED_EDITS:])])


def plan_edit_files(cwd: Path, edits: object,
                    read: Optional[Callable[[str], str]] = None) -> EditFilesPlan | str:
    """Validate and compose an ``edit_files`` batch, reading but writing
    nothing. Returns the :class:`EditFilesPlan`, or the error message
    ``edit_files`` reports when it refuses the whole batch, which names every edit
    that does not fit (:func:`_edits_refused`): a malformed item,
    a path outside *cwd*, a missing file, an ``old`` that matches no single
    region (exact first, else one whitespace-tolerant match, as edit_file), or
    a result that breaks a ``.py``/``.toml`` file that parsed before.

    *read*, when given, supplies each file's current text from its path as the
    call wrote it (a patch-mode overlay) instead of the disk; then no file has
    to exist and ``snapshots`` stays empty."""
    if not isinstance(edits, list) or not edits:
        return (f"Edits {_NO_FILE_CHANGED}`edits` must be a non-empty list of {{path, old, new}} objects. "
                "For a single file, edit_file is simpler.")
    targets: list[Path] = []
    labels: dict[Path, str] = {}
    snapshots: dict[Path, bytes] = {}
    before: dict[Path, str] = {}
    current: dict[Path, str] = {}
    stuck: set[Path] = set()      # files with an edit that does not fit
    unchecked: list[str] = []

    def misfit(label: str, edit: object) -> str:
        """Why *edit* does not fit, "" when it is now part of ``current``."""
        if not isinstance(edit, dict):
            return 'not an object - each edit must be {"path": ..., "old": ..., "new": ...}.'
        path = edit.get("path") or ""
        old  = edit.get("old")
        new  = edit.get("new")
        if not path:
            return "it has no `path`."
        if old is None or new is None:
            return f"{path} needs both `old` and `new`."
        old, new = str(old), str(new)
        if not old:
            return f"{path}: {_EMPTY_OLD_MESSAGE}"
        if old == new:
            return f"{path}: {_IDENTICAL_MESSAGE}"
        try:
            p = _confine(cwd, str(path))
        except PermissionError as e:
            return str(e)
        if read is None and not p.exists():
            return f"File not found: {p}"
        if read is None and not p.is_file():
            return f"Not a file: {p}"

        # Later edits to one file see the text as earlier edits left it.
        if p in stuck:
            unchecked.append(label)
            return ""
        if p in current:
            text = current[p]
        else:
            try:
                if read is None:
                    snapshots[p] = p.read_bytes()
                    like = textfile.load(snapshots[p])
                    if like is None:
                        return _not_text(path)
                    text = textfile.line_feeds(like.text)
                else:
                    text = read(str(path))
            except Exception as e:
                return f"{path}: {e}"
            targets.append(p)
            labels[p] = str(path)
            before[p] = text

        located = _resolve_edit(text, old)
        if located is None:
            stuck.add(p)
            return _edit_miss_message(str(path), old, text)
        start, end, _count, _tolerant = located
        current[p] = text[:start] + new + text[end:]
        return ""

    problems = [(f"edits[{i}]", misfit(f"edits[{i}]", edit)) for i, edit in enumerate(edits)]
    problems = [(label, why) for label, why in problems if why]
    if problems:
        return _edits_refused(problems, len(edits), unchecked)
    for p in targets:
        base = textfile.decode(snapshots[p]) if p in snapshots else before[p]
        rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
        broken = _broken_by_edit(p, base, current[p])
        if broken:
            problems.append(("", f"{rel} would have a {broken}. " + _refusal_advice(broken, current[p], "edits")))
            continue
        unfit = p in snapshots and textfile.unwritable(cast(textfile.TextFile, textfile.load(snapshots[p])), current[p])
        if unfit:
            problems.append(("", f"{rel} would hold {unfit}."))
    if problems:
        return _edits_refused(problems, len(edits))
    return EditFilesPlan(targets, labels, snapshots, before, current, len(edits))


@_reports_in_place_writes
def tool_edit_files(cwd: Path, edits: list, _restricted: bool = True) -> ToolResult:
    """
    Apply the same class of exact-string edit as ``edit_file`` across several
    files in ONE call, all-or-nothing.

    *edits* is a list of ``{"path": ..., "old": ..., "new": ...}`` dicts; each
    replaces the FIRST occurrence of ``old`` with ``new`` in ``path``, exactly
    like ``edit_file`` (this is NOT ``search_replace``, which is a regex).

    Every target file is snapshotted BEFORE anything is written. If any edit
    fails - a bad path, a missing file, a string that does not match, an
    unwritable file - every already-written file is restored from its snapshot
    and the whole call reports which edit failed and why. A caller therefore
    never has to reason about a half-applied multi-file change.
    """
    # ---- Phase 1: validate every edit and snapshot every target, no writes ----
    plan = plan_edit_files(cwd, edits)
    if isinstance(plan, str):
        return ToolResult.error(plan)
    targets, snapshots, current = plan.targets, plan.snapshots, plan.after

    # ---- Phase 2: write, rolling every file back if any write fails ----
    written: list[Path] = []
    for p in targets:
        try:
            _write_keeping_eol(p, cast(textfile.TextFile, textfile.load(snapshots[p])), current[p])
            written.append(p)
        except Exception as e:
            # The failing file is restored too: a file with hard links is written
            # in place and can be left incomplete when its own restore fails.
            rollback_errors = _restore_snapshots(snapshots, written + [p])
            failed_rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
            msg = (f"Edits {_NO_FILE_CHANGED}could not write {failed_rel}: {e}\n"
                   f"Rolled back {len(written) + 1} file(s): none of the {plan.n_edits} edits was made.")
            if rollback_errors:
                msg = f"Failed to write {failed_rel}: {e}"
                # A rollback that itself failed is not reported as clean: name the files
                # that are now suspect.
                msg += ("\nWARNING: the rollback ITSELF failed for: "
                        + "; ".join(rollback_errors)
                        + "\nThese files may hold a partial edit - inspect them "
                        "before continuing.")
            return ToolResult.error(msg)

    # ---- Phase 3: post-write syntax check (same soft check as edit_file) ----
    warnings: list[str] = []
    syntax_ok: dict[Path, Optional[str]] = {}
    for p in targets:
        rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
        warn = _syntax_warning(p, textfile.decode(snapshots[p]),
                               current[p], "edit", rel)
        if warn:
            warnings.append(f"{rel}: {warn}")
        else:
            syntax_ok[p] = textfile.decode(snapshots[p])

    touched = len(targets)
    lines = [f"Applied {plan.n_edits} edit(s) across {touched} file(s):"]
    for p in targets:
        rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
        lines.append(f"  - {rel}")
    for p in targets:
        rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
        lines.append(_changed_lines_note(
            rel, textfile.line_feeds(textfile.decode(snapshots[p])),
            _EOL_RE.sub("\n", current[p])))
    summary = f"edited {touched} file(s) ({plan.n_edits} edit(s))"
    output  = "\n".join(lines)
    result = ToolResult.success(output, summary=summary, shown="")
    if warnings:
        result = result.noted("\n\n[syntax check] " + "\n[syntax check] ".join(warnings),
                              "syntax error", because("syntax_error"))
    result = _with_diagnostics(result, cwd, syntax_ok, _restricted)
    changes = [(p, textfile.decode(snapshots[p]), current[p])
               for p in targets]
    return _with_test_shrink(_with_cut_notes(result, changes), changes)


def _patch_refusal(rel, reason: str, patched: str) -> str:
    """The error for a patch_file call refused because of *reason* in its result *patched*."""
    return (f"Patch NOT applied - {rel} is unchanged: the result would have a "
            f"{reason}. " + _refusal_advice(reason, patched, "patch"))


def broken_result(name: str, cwd: Path, path: str, before: Optional[str], after: str) -> Optional[str]:
    """The error a ``write_file`` or ``patch_file`` call (*name*) answers with when it may not write to *path* or when the
    text *after* it would leave, *before* (None for a new file) until now, is refused, else None. Writes nothing."""
    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return str(e)
    if name == "patch_file":
        broken = _broken_by_edit(p, before or "", after)
        return _patch_refusal(path, broken, after) if broken else None
    broken = _refusal_reason(p, before, after, whole=True)
    return _write_refusal(path, before is not None, broken, after) if broken else None


def _plan_patch(cwd: Path, path: str, diff: str):
    """``(p, like, original, patched)`` for a ``patch_file`` call, or the
    error it answers with. Writes nothing."""
    from .._patch import apply_diff, PatchError

    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return str(e)
    if not p.exists():
        return f"File not found: {p}"
    if not p.is_file():
        return f"Not a file: {p}"
    try:
        like = textfile.load(p.read_bytes())
    except Exception as e:
        return str(e)
    rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
    if like is None:
        return f"Patch NOT applied - {_not_text(rel)}."
    original = textfile.line_feeds(like.text)
    try:
        patched = apply_diff(original, diff)
    except PatchError as e:
        return f"Patch NOT applied - {rel} is unchanged, send the whole diff again: {e}"
    except Exception as e:
        return f"Unexpected patch error: {e}"
    if patched == original:
        return f"Patch NOT applied - the patch changes nothing in {rel}"
    broken = _broken_by_edit(p, original, patched)
    if broken:
        return _patch_refusal(rel, broken, patched)
    unfit = textfile.unwritable(like, patched)
    if unfit:
        return f"Patch NOT applied - {rel} is unchanged: it would hold {unfit}."
    return p, like, original, patched


def patch_call_refusal(cwd: Path, args: dict) -> Optional[str]:
    """Why a ``patch_file`` call is certain to be refused, in the words the
    tool itself would answer with, or None when it can run. Writes nothing;
    the check made before anyone is asked to approve the call
    (``edit_call_refusal``)."""
    path, diff = args.get("path"), args.get("diff")
    if not isinstance(path, str) or not isinstance(diff, str):
        return None
    plan = _plan_patch(cwd, path, diff)
    return plan if isinstance(plan, str) else None


@_reports_in_place_writes
def tool_patch_file(cwd: Path, path: str, diff: str,
                    _restricted: bool = True) -> ToolResult:
    """
    Apply a unified diff to a file.

    The diff must be in standard ``patch -u`` format::

        --- a/path/to/file.py
        +++ b/path/to/file.py
        @@ -10,4 +10,5 @@
         context line
        -old line
        +new line
        +added line

    File-header lines (``---``/``+++``) are optional but recommended.
    Line numbers in ``@@`` headers are used as hints only - minor off-by-one
    errors are tolerated.  Always read the file before generating the diff.
    """
    plan = _plan_patch(cwd, path, diff)
    if isinstance(plan, str):
        return ToolResult.error(plan)
    p, like, original, patched = plan

    try:
        _write_keeping_eol(p, like, patched)
    except Exception as e:
        return ToolResult.error(str(e))

    rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
    # Count changed lines for summary
    orig_lines  = set(original.splitlines())
    patch_lines = set(patched.splitlines())
    added   = len(patch_lines - orig_lines)
    removed = len(orig_lines - patch_lines)
    result = ToolResult.success(
        f"Patched {rel} (+{added} / -{removed} lines)\n"
        + _changed_lines_note(rel, _EOL_RE.sub("\n", original), _EOL_RE.sub("\n", patched)),
        summary=f"patched {rel} (+{added} / -{removed})",
        shown="",
    )
    warn = _syntax_warning(p, original, patched, "patch", rel)
    if warn:
        result = result.noted(f"\n\n[syntax check] {warn}", "syntax error",
                              because("syntax_error"))
    else:
        result = _with_diagnostics(result, cwd, {p: original}, _restricted)
    changes = [(p, original, patched)]
    return _with_test_shrink(_with_cut_notes(result, changes), changes)


_Allowed = Optional[Callable[..., bool]]        # the check of a session's scope, None without one


def _outside(allowed: _Allowed, cwd: Path, path: Path, folder: bool = False) -> bool:
    """Whether the check of the session's scope, *allowed*, leaves *path* out."""
    return allowed is not None and not allowed(
        str(path.relative_to(cwd) if path.is_relative_to(cwd) else path), folder)


def _by_scope(allowed: _Allowed, cwd: Path) -> Callable[[str], object]:
    """The *group* of ``data_guard.near_glob`` for *allowed*: two names of a folder count as one
    only when the scope says the same of every file below them (``place`` of *allowed*)."""
    place = getattr(allowed, "place", None)
    if place is None:
        return lambda folder: _outside(allowed, cwd, Path(folder), True)
    return lambda folder: place(_os_path.relpath(folder, cwd))


def _outside_note(count: int) -> str:
    """The line that says how many files or folders the scope left out."""
    return f"\n[{count} outside this session's scope, left out]" if count else ""


def _in_data(allowed: _Allowed, cwd: Path, path: Path) -> bool:
    """Whether *path* is in a folder the session is not told anything about
    (``hides`` of *allowed*)."""
    hides = getattr(allowed, "hides", None)
    return hides is not None and hides(
        str(path.relative_to(cwd) if path.is_relative_to(cwd) else path))


def _data_note(allowed: _Allowed, base: Path) -> str:
    """The line for a look at *base* that left localm's data folder out, or ""."""
    note = getattr(allowed, "data_note", None)
    return note(base) if note is not None else ""


def _far_note(allowed: _Allowed, cwd: Path, names: Iterable[str]) -> str:
    """The line for the links to another computer that a look left out: of *names*, relative to
    *cwd*, those the session may be told of. Nothing is asked about a link itself that would
    follow it."""
    in_scope = getattr(allowed, "in_scope", allowed)

    def scoped(name: str) -> bool:
        if in_scope is None:
            return True
        # A link that stands for a folder may hold files of the scope.
        link = cwd / name
        return in_scope(name, _data_guard.far_share(link.parent, cwd) is None and _data_guard.listed_as_folder(link))

    told = {name: _data_guard.far_share(cwd / name, cwd) for name in set(names)
            if not _in_data(allowed, cwd, (cwd / name).parent) and scoped(name)}
    return _data_guard.far_note((name for name, share in told.items() if share),
                                (name for name, share in told.items() if share == ""))


def tool_list_dir(cwd: Path, path: str = ".", _allowed: _Allowed = None) -> ToolResult:
    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return ToolResult.error(str(e))
    if not p.exists():
        return ToolResult.error(f"Path not found: {p}")
    if not p.is_dir():
        return ToolResult.error(f"Not a directory: {p}")

    children = list(p.iterdir())
    gone = [e for e in children if _data_guard.is_far_link(e, cwd)]
    base = cwd.resolve()
    far = [e.relative_to(base).as_posix() if e.is_relative_to(base) else e.name for e in gone]
    there = sorted((e for e in children if e not in gone), key=lambda e: (e.is_file(), e.name.lower()))
    there = [e for e in there if not _in_data(_allowed, cwd, e)]
    entries = [e for e in there if not _outside(_allowed, cwd, e, e.is_dir())]
    lines = []
    for e in entries[:200]:
        if e.is_dir():
            lines.append(f"  {e.name}/")
        else:
            size = e.stat().st_size
            sz   = f"{size/1e6:.1f}M" if size >= 1e6 else f"{size/1e3:.0f}k" if size >= 1e3 else f"{size}B"
            lines.append(f"  {e.name}  [{sz}]")

    rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
    output = f"{rel}/\n" + "\n".join(lines)
    if len(entries) > 200:
        output += f"\n  ... ({len(entries) - 200} more entries)"
    output += _outside_note(len(there) - len(entries)) + _data_note(_allowed, p) + _far_note(_allowed, cwd, far)
    return ToolResult.success(output, summary=f"{rel}/ - {len(entries)} entries")


def tool_tree(
    cwd: Path,
    path: str = ".",
    max_depth: int = 3,
    max_files: int = 300,
    _allowed: _Allowed = None,
) -> ToolResult:
    """Recursive directory tree with file sizes."""
    try:
        root = _confine(cwd, path)
    except PermissionError as e:
        return ToolResult.error(str(e))
    if not root.exists():
        return ToolResult.error(f"Path not found: {root}")
    if not root.is_dir():
        return ToolResult.error(f"Not a directory: {root}")

    _IGNORE = {
        ".git", "__pycache__", ".mypy_cache", ".pytest_cache",
        "node_modules", ".venv", "venv", ".tox", "dist", "build",
        "*.egg-info", ".localcoder",
    }

    lines: list[str] = []
    total = left_out = 0
    limit_hit = False
    cwd_resolved = cwd.resolve()
    escaped: list[str] = []
    far: list[str] = []

    def _inside(entry: Path) -> bool:
        """Whether *entry* resolves to a location still inside the project root.

        A directory symlink or a Windows junction is an ordinary entry to
        ``iterdir``/``is_dir``, so descending one walks outside the root. See
        test_tree_does_not_walk_out_of_the_project_root.
        """
        try:
            return entry.resolve().is_relative_to(cwd_resolved)
        except OSError:
            return False

    def _fmt_size(n: int) -> str:
        if n >= 1_000_000:
            return f"{n/1e6:.1f}M"
        if n >= 1_000:
            return f"{n/1e3:.0f}k"
        return f"{n}B"

    def _walk(dirpath: Path, prefix: str, depth: int) -> None:
        nonlocal total, limit_hit, left_out
        if depth > max_depth or total >= max_files:
            return
        try:
            listed = [e for e in dirpath.iterdir() if e.name not in _IGNORE and not e.name.endswith(".egg-info")]
            # Before anything asks an entry what it is: that follows a link.
            gone = [e for e in listed if not _in_data(_allowed, cwd, e) and _data_guard.is_far_link(e, cwd)]
            far.extend(_os_path.relpath(e, cwd_resolved).replace(os.sep, "/") for e in gone)
            entries = sorted((e for e in listed if e not in gone), key=lambda e: (e.is_file(), e.name.lower()))
        except PermissionError:
            return
        kept = []
        for e in entries:
            if _in_data(_allowed, cwd, e):
                continue
            if not _inside(e):
                escaped.append(e.name)
            elif _outside(_allowed, cwd, e, e.is_dir()):
                left_out += 1
            else:
                kept.append(e)
        entries = kept
        for i, entry in enumerate(entries):
            if total >= max_files:
                limit_hit = True
                return
            connector = "└── " if i == len(entries) - 1 else "├── "
            if entry.is_dir():
                lines.append(f"{prefix}{connector}{entry.name}/")
                extension = "    " if i == len(entries) - 1 else "│   "
                _walk(entry, prefix + extension, depth + 1)
            else:
                total += 1
                try:
                    sz = _fmt_size(entry.stat().st_size)
                except OSError:
                    sz = "?"
                lines.append(f"{prefix}{connector}{entry.name}  [{sz}]")

    rel = root.relative_to(cwd) if root.is_relative_to(cwd) else root
    lines.append(f"{rel}/")
    _walk(root, "", 1)
    if limit_hit:
        lines.append(
            f"    ... (file limit {max_files} reached - entries "
            "omitted; raise max_files or point tree at a subdirectory)"
        )
    if escaped:
        shown = ", ".join(sorted(set(escaped))[:5])
        lines.append(
            f"    ... ({len(escaped)} entr{'y' if len(escaped) == 1 else 'ies'} "
            f"link outside the project root and were not followed: {shown})"
        )
    return ToolResult.success(
        "\n".join(lines) + _outside_note(left_out) + _data_note(_allowed, root) + _far_note(_allowed, cwd, far),
        summary=f"tree {rel}/ ({total} files)",
    )


_JSON_GAP = re.compile(r"[ \t\r\n,:]*")


def _past_gap(text: str, at: int) -> int:
    return cast("re.Match[str]", _JSON_GAP.match(text, at)).end()

def _json_parts(text: str, at: int) -> tuple[dict, int]:
    """The values of the JSON object or array that starts at *at* in *text*, as
    ``{key or index: (start, end)}``, and the place of its closing bracket."""
    decoder, parts, keyed = json.JSONDecoder(), {}, text[at] == "{"
    at = _past_gap(text, at + 1)
    while text[at] not in "]}":
        key = len(parts)
        if keyed:
            key, at = decoder.raw_decode(text, at)
            at = _past_gap(text, at)
        end = decoder.raw_decode(text, at)[1]
        parts[key] = (at, end)
        at = _past_gap(text, end)
    return parts, at


def _json_like(text: str, span: tuple[int, int], value, step: str) -> str:
    """*value* as JSON laid out as the text at *span*, which it is to replace."""
    old = text[span[0]:span[1]]
    ascii_only = old.isascii() and "\\u" in old
    if not isinstance(value, list) or not value or "\n" not in (old if old.strip("[] \n") else text):
        return json.dumps(value, ensure_ascii=ascii_only)
    line = text[text.rfind("\n", 0, span[0]) + 1:span[0]]
    outer = line[:len(line) - len(line.lstrip())]
    items = ",\n".join(outer + step + json.dumps(item, ensure_ascii=ascii_only) for item in value)
    return f"[\n{items}\n{outer}]"


def _with_cell(text: str, index: int, source: str, cell_type: Optional[str]) -> str:
    """The notebook *text* (LF line endings) with the source, and the type when
    given, of cell *index* replaced. Everything else stays as written."""
    lines = source.splitlines()
    values: dict = {"source": [line + "\n" for line in lines[:-1]] + lines[-1:]}
    top = _json_parts(text, text.index("{"))[0]
    cell = _json_parts(text, top["cells"][0])[0][index]
    parts, close = _json_parts(text, cell[0])
    if "source" in parts and text[parts["source"][0]] == '"':
        values["source"] = source
    if cell_type is not None:
        values["cell_type"] = cell_type
        if cell_type == "code":
            values.update({k: v for k, v in (("outputs", []), ("execution_count", None)) if k not in parts})
    indent = re.match(r"\s*\{[ \t]*\n([ \t]+)", text)
    step = indent[1] if indent else " "
    changes = [(*parts[k], _json_like(text, parts[k], v, step)) for k, v in values.items() if k in parts]
    added = "".join(f", {json.dumps(k)}: {json.dumps(v)}" for k, v in values.items() if k not in parts)
    if added:
        last = max(end for _start, end in parts.values()) if parts else close
        changes.append((last, last, added))
    for start, end, new in sorted(changes, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def _plan_notebook(cwd: Path, path: str, cell_index: int, source: str,
                   cell_type: Optional[str] = None):
    """``(p, like, text)`` for an ``edit_notebook_cell`` call, or the error it
    answers with. Writes nothing."""
    try:
        p = _confine(cwd, path)
    except PermissionError as e:
        return str(e)
    if not p.exists():
        return f"File not found: {p}"
    if p.suffix != ".ipynb":
        return f"Not a notebook: {p}"
    try:
        like = textfile.load(p.read_bytes())
        if like is None:
            return _not_text(path)
        nb = json.loads(like.text)
    except Exception as e:
        return f"Failed to parse notebook: {e}"

    cells = nb.get("cells", [])
    if not (0 <= cell_index < len(cells)):
        return f"Cell index {cell_index} out of range (notebook has {len(cells)} cells)"

    if cell_type is not None and cell_type not in ("code", "markdown", "raw"):
        return f"Invalid cell_type: {cell_type!r}  (use code/markdown/raw)"
    text = _with_cell(textfile.line_feeds(like.text), cell_index, source, cell_type)
    unfit = textfile.unwritable(like, text)
    if unfit:
        return f"Cell NOT updated - {path} is unchanged: it would hold {unfit}."
    return p, like, text


def notebook_call_refusal(cwd: Path, args: dict) -> Optional[str]:
    """Why an ``edit_notebook_cell`` call is certain to be refused, or None."""
    path, index, source = args.get("path"), args.get("cell_index"), args.get("source")
    if not isinstance(path, str) or not isinstance(index, int) or not isinstance(source, str):
        return None
    plan = _plan_notebook(cwd, path, index, source, args.get("cell_type"))
    return plan if isinstance(plan, str) else None


@_reports_in_place_writes
def tool_edit_notebook_cell(
    cwd: Path,
    path: str,
    cell_index: int,
    source: str,
    cell_type: Optional[str] = None,
) -> ToolResult:
    """Replace the source of a single notebook cell."""
    plan = _plan_notebook(cwd, path, cell_index, source, cell_type)
    if isinstance(plan, str):
        return ToolResult.error(plan)
    p, like, text = plan
    try:
        _write_keeping_eol(p, like, text)
    except Exception as e:
        return ToolResult.error(f"Failed to write notebook: {e}")

    rel = p.relative_to(cwd) if p.is_relative_to(cwd) else p
    return ToolResult.success(
        f"Updated cell {cell_index} in {rel}",
        summary=f"edited cell {cell_index} in {rel}",
    )


def tool_search_files(cwd: Path, pattern: str, path: str = ".",
                      _allowed: _Allowed = None) -> ToolResult:
    try:
        base = _confine(cwd, path)
    except PermissionError as e:
        return ToolResult.error(str(e))
    if not base.exists():
        return ToolResult.error(f"Path not found: {base}")
    if not base.is_dir():
        return ToolResult.error(f"Not a directory: {base}")
    cwd_resolved = cwd.resolve()
    fixed = re.split(r"[*?\[]", pattern, maxsplit=1)[0]
    wild = pattern[len(fixed):]
    place = _os_path.abspath(_os_path.join(base, _os_path.dirname(fixed) if wild else fixed))
    if (is_unc_or_device_path(pattern) or ".." in re.split(r"[\\/]", wild)
            or not Path(place).is_relative_to(cwd_resolved)):
        return ToolResult.error(f"'{pattern}' resolves outside the working directory '{cwd_resolved}'. "
                                "All file operations must stay within the project root.")
    far: set[str] = set()
    # A separator at the end of the pattern names no folder of its own.
    walked = pattern.rstrip("/\\") or pattern
    try:
        group = _by_scope(_allowed, cwd)
        matches = set(_data_guard.near_glob(base, walked, cwd, far, group=group))
        # Bare filename patterns match only the top level, so subdirectories are
        # searched as well.
        if not Path(pattern).is_absolute() and "/" not in pattern \
                and "\\" not in pattern and "**" not in pattern:
            matches |= set(_data_guard.near_glob(base, "**/" + walked, cwd, far, group=group))
        matches = sorted(matches)
    except Exception as e:
        return ToolResult.error(str(e))

    # Filter results that lie outside cwd, reached through a link
    there = [m for m in matches if not _in_data(_allowed, cwd, Path(m))
             and Path(m).resolve().is_relative_to(cwd_resolved)]
    matches = [m for m in there if not _outside(_allowed, cwd, Path(m), _os_path.isdir(m))]
    note = _outside_note(len(there) - len(matches)) + _data_note(_allowed, base) + _far_note(_allowed, cwd, far)

    if not matches:
        return ToolResult.success("No files matched." + note, summary="0 matches", outcome=NOTHING)

    rel_matches = []
    for m in matches[:200]:
        try:
            rel_matches.append(str(Path(m).relative_to(cwd)))
        except ValueError:
            rel_matches.append(m)

    output = "\n".join(rel_matches)
    trunc  = len(matches) > 200
    if trunc:
        output += f"\n... ({len(matches) - 200} more)"
    return ToolResult(
        ok=True,
        output=output + note,
        summary=f"{len(matches)} file(s) matched '{pattern}'",
        truncated=trunc,
    )


# ---------------------------------------------------------------------------
#  grep: caps, skip rules, and the streaming matcher
# ---------------------------------------------------------------------------

# Fallback values for grep's three caps. Each is overridable per call
# (max_per_file, max_output_lines, max_file_bytes) and via the matching
# coder_grep_* config key. Every cap that bites is reported in the output.
_GREP_MAX_PER_FILE     = 20          # hits shown per file (the rest are COUNTED)
_GREP_MAX_OUTPUT_LINES = 300         # output lines before the sweep stops
_GREP_MAX_FILE_BYTES   = 4 * 1024 * 1024   # per-file size cap

# Bytes sniffed to tell text from binary: a NUL in the first chunk means binary.
# The known-text extensions below skip the sniff entirely.
_GREP_SNIFF_BYTES = 4096


def _holds_something(folder: Path) -> bool:
    """Whether *folder* has an entry; True when it cannot be listed."""
    try:
        with os.scandir(folder) as entries:
            return next(entries, None) is not None
    except OSError:
        return True


def _grep_config() -> dict:
    """The config dict for grep's cap settings, or {} if config is unreadable.

    Read ONCE per search and passed to each _grep_cap call: three separate
    load_config() calls per grep would be three file reads for one search.
    Never raises - a search must not fail because config could not be read."""
    try:
        from localm.config import load_config
        cfg = load_config()
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _grep_cap(arg_value, cfg: dict, config_key: str, fallback: int) -> int:
    """Resolve one grep cap: explicit call arg > config key > module default.

    ``None`` means "not specified" (fall through); an explicit ``0`` means NO
    CAP and is honoured as such, which is why the sentinel is None and not 0.
    Never raises - a broken config value falls back to the default rather than
    failing the search."""
    if arg_value is not None:
        try:
            return max(0, int(arg_value))
        except (TypeError, ValueError):
            pass
    raw = cfg.get(config_key)
    if raw is not None:
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            pass
    return fallback


_SOURCE_EXTS = frozenset(_endings("text"))


def _is_probably_binary(fp: Path) -> bool:
    """True if *fp* looks like a binary file.

    Known-text extensions (use ``text`` of the language table and the indexer's
    text types) short-circuit to False; everything else is
    sniffed for a NUL byte, so an extensionless Makefile or LICENSE is still
    searched while a .pyc or a pack file is not.
    """
    ext = fp.suffix.lower()
    if ext in _SOURCE_EXTS or ext in _TEXT_EXTS:
        return False
    try:
        with fp.open("rb") as fh:
            head = fh.read(_GREP_SNIFF_BYTES)
            return b"\x00" in head and not head.startswith((b"\xff\xfe", b"\xfe\xff"))
    except Exception:
        return False   # unreadable is reported separately, not as "binary"


def _grep_file_hits(fp: Path, rx, context: int, cap: int,
                    text: Optional[str] = None) -> tuple[list, int]:
    """Stream *fp* one line at a time and collect matches.

    Returns ``(hits, total)``: up to *cap* hits as
    ``(lineno, context_lines, hit_offset)``, and the TOTAL number of matching
    lines in the file. The total keeps counting past the cap (a bare
    ``rx.search`` per line, no context bookkeeping) so the "N more match(es)
    not shown" note stays exact instead of degrading to "at least N".

    The file is never materialised: only the trailing *context* lines are held,
    plus the windows of hits still collecting their following context.
    """
    if text is None and not textfile.is_utf8(fp):
        text = textfile.read_text(fp)
    before: deque = deque(maxlen=context)
    pending: list = []   # [lineno, window, hit_offset, wanted_len] - awaiting trailing context
    hits:    list = []
    total = 0
    with (io.StringIO(text) if text is not None
          else fp.open("r", encoding="utf-8", errors="replace")) as fh:
        for lineno, raw in enumerate(fh, 1):
            # Text mode is universal-newline, so CR LF and a lone CR arrive already
            # translated; stripping the trailing newline is the whole job.
            line = raw.rstrip("\n")
            if pending:
                still = []
                for entry in pending:
                    entry[1].append(line)
                    if len(entry[1]) >= entry[3]:
                        hits.append((entry[0], entry[1], entry[2]))
                    else:
                        still.append(entry)
                pending = still
            # A single line longer than the cap is skipped rather than searched.
            if len(line) > _MODEL_REGEX_MAX_LINE:
                continue
            if _run_model_regex(rx.search, line):
                total += 1
                if cap <= 0 or len(hits) + len(pending) < cap:
                    window = list(before) + [line]
                    hit_offset = len(before)
                    wanted = len(window) + context
                    if len(window) >= wanted:
                        # With context=0 the hit line is the whole window, so it closes here.
                        hits.append((lineno, window, hit_offset))
                    else:
                        pending.append([lineno, window, hit_offset, wanted])
            if context > 0:
                before.append(line)
    # Hits still short of their trailing context at EOF.
    hits.extend((entry[0], entry[1], entry[2]) for entry in pending)
    return hits, total


def tool_grep(cwd: Path, pattern: str, path: str = ".", glob: str = "",
              context: int = 2, max_per_file: Optional[int] = None,
              max_output_lines: Optional[int] = None,
              max_file_bytes: Optional[int] = None, _overlay=None,
              _allowed: _Allowed = None) -> ToolResult:
    """Search file contents with a regex pattern (pure Python, no external tools).

    Files are streamed line by line rather than read whole, and three classes of
    file are skipped before any content is read: those under a noise directory
    (the indexer's ``_SKIP_DIRS``: .git, node_modules, __pycache__, .venv, ...),
    binaries, and files over the size cap. Every skip is COUNTED and reported,
    so a narrowed search never masquerades as a complete one.

    The caps (*max_per_file*, *max_output_lines*, *max_file_bytes*) default to
    the ``coder_grep_*`` config settings; pass a value to override one for a
    single call, or 0 for "no cap".
    """
    try:
        base = _confine(cwd, path)
    except PermissionError as e:
        return ToolResult.error(str(e))

    cfg = _grep_config()
    per_file_cap = _grep_cap(max_per_file, cfg, "coder_grep_max_per_file",
                             _GREP_MAX_PER_FILE)
    output_cap   = _grep_cap(max_output_lines, cfg, "coder_grep_max_output_lines",
                             _GREP_MAX_OUTPUT_LINES)
    size_cap     = _grep_cap(max_file_bytes, cfg, "coder_grep_max_file_bytes",
                             _GREP_MAX_FILE_BYTES)
    context = max(0, int(context))

    file_glob = glob or "**/*"
    if not base.exists() and not (
            _overlay is not None and list(_overlay.new_files(base, file_glob))):
        return ToolResult.error(f"Path not found: {base}")
    # A noise directory the caller names in glob= is searched rather than skipped.
    requested = {seg for seg in file_glob.replace("\\", "/").split("/")
                 if seg in _SKIP_DIRS}
    prune_dirs = _SKIP_DIRS - requested
    far: set[str] = set()
    pruned: list[str] = []      # noise directories the walk did not enter
    candidates = (sorted(Path(m) for m in _data_guard.near_glob(
                      base, file_glob, cwd, far, like_pathlib=True,
                      prune=frozenset(prune_dirs), pruned=pruned, group=_by_scope(_allowed, cwd)))
                  if base.is_dir() else [base])

    try:
        rx = _compile_model_pattern(pattern, _model_regex_flags(ignore_case=True))
    except _ModelRegexInvalid as e:
        return ToolResult.error(f"Invalid regex: {e}")
    except _ModelRegexUnavailable as e:
        return ToolResult.error(str(e))

    # ---- Pre-filter: decide what to read BEFORE reading anything ----
    # Checks run in this order: name-only checks, one stat (regular file), the
    # cwd-confinement resolve, the scope, the size, then the binary sniff, which is
    # the only step that opens the file.
    #
    # Confinement gates every file that is read: a traversal glob makes base.glob()
    # climb above the project root, so the resolved path is checked back inside cwd
    # before the sniff opens anything (_confine() covers the path arg only, not the
    # glob arg). normcase both sides so the prefix test is case-correct on Windows;
    # realpath is what Path.resolve() calls without the Path object churn.
    cwd_prefix = _os_path.normcase(str(cwd.resolve()))
    cwd_prefix_sep = cwd_prefix + os.sep
    base_depth = len(base.parts)
    files: list[Path] = []
    skipped_noise: set = set()
    for folder in map(Path, pruned):
        # Named by the outermost noise directory below the search root.
        noise_at = next(i for i in range(len(base.parts), len(folder.parts))
                        if folder.parts[i] in prune_dirs)
        if (not _in_data(_allowed, cwd, Path(*folder.parts[:noise_at + 1]))
                and _holds_something(folder)):
            skipped_noise.add(folder.parts[noise_at])
    skipped_binary = skipped_large = skipped_localm = left_out = 0
    guard_targets = _data_guard.protected_targets()
    for fp in candidates:
        # Noise directories are pruned by name and only below the search root, so
        # pointing path= at one still searches it.
        noise_at = next((i for i in range(base_depth, len(fp.parts) - 1)
                         if fp.parts[i] in prune_dirs), None)
        if noise_at is not None:
            # Count the directory itself, not each entry under it: glob yields
            # directories as well as files. One the session does not see is not named.
            if not _in_data(_allowed, cwd, Path(*fp.parts[:noise_at + 1])):
                skipped_noise.add(fp.parts[noise_at])
            continue
        if _in_data(_allowed, cwd, fp):
            continue
        try:
            st = fp.stat()
        except OSError:
            continue          # vanished or unstattable: nothing to search
        if not _stat.S_ISREG(st.st_mode):
            continue
        real = _os_path.normcase(_os_path.realpath(fp))
        if real != cwd_prefix and not real.startswith(cwd_prefix_sep):
            continue
        if _outside(_allowed, cwd, fp):
            left_out += 1
            continue
        if size_cap and st.st_size > size_cap:
            skipped_large += 1
            continue
        if _data_guard.protected_file(fp, targets=guard_targets):
            skipped_localm += 1
            continue
        if _is_probably_binary(fp):
            skipped_binary += 1
            continue
        files.append(fp)
    if _overlay is not None:
        files.extend(f for f in _overlay.new_files(base, file_glob)
                     if not _in_data(_allowed, cwd, f) and not any(part in prune_dirs for part in f.parts[base_depth:-1])
                     and not _outside(_allowed, cwd, f))

    results = []
    total_hits = 0
    capped_note = ""
    unreadable = []  # files we could not read, surfaced below so coverage stays honest
    for file_idx, fp in enumerate(files):
        try:
            hits, hit_total = _grep_file_hits(
                fp, rx, context, per_file_cap,
                text=_overlay.current(fp) if _overlay is not None else None)
        except (_ModelRegexTooSlow, _ModelRegexTooExpensive) as e:
            # Ordered before the generic handler below, which would otherwise catch
            # MemoryError and file it as an unreadable file. A pattern too slow or too
            # memory-hungry aborts the call instead of returning a partial result.
            return ToolResult.error(str(e))
        except Exception:
            # Record the skip rather than silencing it.
            try:
                unreadable.append(str(fp.relative_to(cwd)))
            except ValueError:
                unreadable.append(str(fp))
            continue

        if hits:
            try:
                rel = fp.relative_to(cwd)
            except ValueError:
                rel = fp
            results.append(f"## {rel}")
            for lineno, ctx_lines, hit_offset in hits:
                for j, ctx_line in enumerate(ctx_lines):
                    marker = "→ " if j == hit_offset else "  "
                    results.append(f"{marker}{lineno - hit_offset + j:4d}: {ctx_line}")
                results.append("")
            if hit_total > len(hits):
                results.append(f"[... {hit_total - len(hits)} more match(es) in {rel} not shown]")
                results.append("")
            total_hits += hit_total
            if output_cap and len(results) > output_cap:
                remaining = len(files) - file_idx - 1
                if remaining:
                    capped_note = (
                        f"\n[output cap reached - {remaining} more file(s) were NOT "
                        "searched; narrow the search with glob= or path= to cover them]"
                    )
                break

    # Note unreadable files.
    unreadable_note = ""
    if unreadable:
        shown = ", ".join(unreadable[:20])
        if len(unreadable) > 20:
            shown += f", ... (+{len(unreadable) - 20} more)"
        unreadable_note = (
            f"\n[{len(unreadable)} file(s) could not be read and were not searched: {shown}]"
        )

    # Note the pre-filter skips.
    skipped_note = ""
    reasons = []
    if skipped_noise:
        # Name the directories actually skipped and how to search them anyway.
        named = ", ".join(sorted(skipped_noise)[:6])
        if len(skipped_noise) > 6:
            named += f", +{len(skipped_noise) - 6} more"
        reasons.append(f"noise dir(s) {named} (search one anyway by naming it "
                       "in path= or glob=)")
    if skipped_binary:
        reasons.append(f"{skipped_binary} binary file(s)")
    if skipped_localm:
        reasons.append(f"{skipped_localm} file(s) holding localm's own keys or "
                       "settings")
    if skipped_large:
        reasons.append(f"{skipped_large} file(s) over the "
                       f"{size_cap / (1024 * 1024):.1f} MB size cap "
                       "(raise with max_file_bytes=)")
    if reasons:
        skipped_note = ("\n[not searched: " + "; ".join(reasons) + "]")
    skipped_note += _outside_note(left_out) + _data_note(_allowed, base) + _far_note(_allowed, cwd, far)

    if not results:
        msg = f"No matches for '{pattern}'"
        if skipped_note:
            msg += skipped_note
        if unreadable_note:
            msg += unreadable_note
        return ToolResult.success(msg, summary="0 matches", outcome=NOTHING)
    if capped_note:
        results.append(capped_note)
    if skipped_note:
        results.append(skipped_note)
    if unreadable_note:
        results.append(unreadable_note)

    output, trunc = _truncate("\n".join(results))
    return ToolResult(
        ok=True,
        output=output,
        summary=f"{total_hits} match(es) for '{pattern}'",
        truncated=trunc,
    )


def search_replace_preview(cwd: Path, args: dict, restricted: bool = False,
                           allowed: _Allowed = None) -> Optional[ToolResult]:
    """What a ``search_replace`` call would answer, from the tool's own dry run,
    which writes nothing. None for a call that is a dry run itself or whose
    arguments the tool cannot take."""
    pattern, replacement = args.get("pattern"), args.get("replacement")
    if not isinstance(pattern, str) or not isinstance(replacement, str) or flag_is_set(args.get("dry_run")):
        return None
    return tool_search_replace(cwd, pattern, replacement, args.get("glob") or "**/*",
                               dry_run=True, _restricted=restricted, _allowed=allowed)


def pattern_in_files(pattern: str, files: Iterable[Path]) -> bool:
    """Whether :func:`tool_search_replace` finds *pattern* in one of *files*. False for a
    pattern it refuses, and for files that cannot be read."""
    try:
        rx = _compile_model_pattern(pattern, _model_regex_flags())
        for path in files:
            try:
                text = textfile.read_text(path)
            except OSError:
                continue
            if _run_model_regex(rx.search, text):
                return True
    except (_ModelRegexInvalid, _ModelRegexUnavailable, _ModelRegexTooSlow, _ModelRegexTooExpensive):
        pass
    return False


@_reports_in_place_writes
def tool_search_replace(
    cwd: Path,
    pattern: str,
    replacement: str,
    glob: str = "**/*",
    dry_run: bool = False,
    _restricted: bool = False,
    _overlay=None,
    _allowed: _Allowed = None,
) -> ToolResult:
    """
    Search for *pattern* across files and replace all matches.

    Parameters
    ----------
    pattern:
        Python regex.  Applied with ``re.MULTILINE``.
    replacement:
        Replacement string (supports ``\\1`` back-references).
    glob:
        File filter applied relative to *cwd* (default: all files).
    dry_run:
        When True, report what would change without modifying anything.
    _restricted:
        Set by the dispatcher for a restricted session. A matching file inside a
        ``RESTRICTED_UNWRITABLE_DIRS`` directory, in a folder such an entry
        redirects to, with another hard link, or named by the project config's
        ``memory_file`` is left unchanged and listed in the output; when every
        match is such a file, the call is an error.
    _allowed:
        The check of what the session may see. Files it says no to are left out and counted,
        except those it ``hides``, which the answer says nothing about.

    A file over the ``coder_grep_max_file_bytes`` cap is not searched and is
    named in the output, whatever else the call returns.
    """
    try:
        rx = _compile_model_pattern(pattern, _model_regex_flags())
    except _ModelRegexInvalid as e:
        return ToolResult.error(f"search_replace {_NO_FILE_CHANGED}Invalid regex: {e}")
    except _ModelRegexUnavailable as e:
        return ToolResult.error(f"search_replace {_NO_FILE_CHANGED}{e}")

    # Reuse grep's configured per-file size cap.
    size_cap = _grep_cap(None, _grep_config(), "coder_grep_max_file_bytes",
                         _GREP_MAX_FILE_BYTES)

    # Confine glob results to cwd: a traversal glob makes cwd.glob() climb above the
    # project root, so matches are filtered back inside cwd before anything on disk
    # is touched.
    cwd_resolved = cwd.resolve()
    far: set[str] = set()
    candidates = sorted(
        p for p in map(Path, _data_guard.near_glob(cwd, glob, cwd, far, like_pathlib=True, group=_by_scope(_allowed, cwd)))
        if p.is_file() and p.resolve().is_relative_to(cwd_resolved)
    )
    if _overlay is not None:
        candidates = sorted({*candidates, *_overlay.new_files(cwd, glob)})
    candidates = [p for p in candidates if not _in_data(_allowed, cwd, p)]
    there = len(candidates)
    candidates = [p for p in candidates if not _outside(_allowed, cwd, p)]
    changes: list[tuple[Path, Path, str, int, bytes]] = []  # (abs, rel, new_text, count, old_bytes)
    joins: list[str] = []       # warnings for files whose lines the replacement joined
    joined_files: set[Path] = set()
    unreadable: list[str] = []  # files we could not read; a replacement may be left partial
    locked: list[str] = []      # matching files a restricted session may not change
    memory_locked: list[str] = []  # the same, for the file named by memory_file
    memory_memo: dict = {}
    redirects: Optional[tuple[Path, ...]] = None
    if _restricted:
        try:
            redirects = unwritable_redirects(cwd_resolved)
        except OSError as e:
            return ToolResult.error(
                f"search_replace changed nothing: could not check the project for "
                f".localcoder or .git links ({e}).")

    oversized: list[str] = []   # skipped by the size cap, reported not silenced
    guarded: list[str] = []     # localm's own keys or settings, never read or written
    unchanged: list[str] = []   # matched, but the replacement gives the same text
    binary: list[str] = []      # matching files that are no text
    guard_targets = _data_guard.protected_targets()
    for fp in candidates:
        if _data_guard.protected_file(fp, targets=guard_targets):
            try:
                guarded.append(str(fp.relative_to(cwd)))
            except ValueError:
                guarded.append(str(fp))
            continue
        try:
            if size_cap > 0 and fp.exists() and fp.stat().st_size > size_cap:
                try:
                    oversized.append(str(fp.relative_to(cwd)))
                except ValueError:
                    oversized.append(str(fp))
                continue
            # Two reads that must stay separate. old_bytes (read_bytes, no
            # translation) is the pre-change snapshot for the changed-files/undo
            # tracker and the line endings the write keeps; text (read_text,
            # universal-newline translation on) is what the regex substitution runs
            # against. diffutil.compute_search_replace_diff normalises old_bytes the
            # same way.
            overlaid = _overlay.current(fp) if _overlay is not None else None
            if overlaid is None:
                old_bytes = fp.read_bytes()
                text = textfile.line_feeds(textfile.decode(old_bytes))
            else:
                old_bytes = overlaid.encode("utf-8")
                text = overlaid
        except Exception:
            # Record the skip rather than silencing it.
            try:
                unreadable.append(str(fp.relative_to(cwd)))
            except ValueError:
                unreadable.append(str(fp))
            continue
        try:
            matches = _run_model_regex(rx.findall, text)
            if not matches:
                continue
            new_text = _run_model_regex(rx.sub, replacement, text)
            joined = _joined_lines(rx, replacement, text, new_text)
        except (_ModelRegexTooSlow, _ModelRegexTooExpensive) as e:
            # Abort before writing anything: changes is applied after this loop, so
            # returning here leaves the working tree untouched.
            return ToolResult.error(f"search_replace {_NO_FILE_CHANGED}{e}")
        try:
            rel = fp.relative_to(cwd)
        except ValueError:
            rel = fp
        if new_text == text:
            unchanged.append(str(rel))
            continue
        like = textfile.load(old_bytes)
        if like is None:
            binary.append(str(rel))
            continue
        if _restricted and (
                unwritable_component(rel.parts) is not None
                or unwritable_file_name(fp.name)
                or unwritable_file_name(fp.resolve().name)
                or inside_unwritable_dir(cwd_resolved, fp.resolve(), redirects)
                or (fp.exists() and has_other_hard_link(fp.resolve()))):
            locked.append(str(rel))
            continue
        if _restricted and _is_configured_memory(cwd, fp.resolve(), memory_memo):
            memory_locked.append(str(rel))
            continue
        cut = _refusal_reason(fp, text, new_text, syntax=False)
        if cut:
            return ToolResult.error(
                f"search_replace {_NO_FILE_CHANGED}{rel} would "
                f"have a {cut}. Make `replacement` close every bracket, brace and "
                "string it opens.")
        unfit = textfile.unwritable(like, new_text)
        if unfit:
            return ToolResult.error(
                f"search_replace {_NO_FILE_CHANGED}{rel} would hold {unfit}.")
        changes.append((fp, rel, new_text, len(matches), old_bytes))
        note = _joined_lines_note(rel, text, new_text, joined)
        if note:
            joins.append(note)
            joined_files.add(fp)

    # Warn about unreadable files: matches in them were skipped, not applied, so the
    # replacement may be partial.
    unreadable_note = _outside_note(there - len(candidates)) + _data_note(_allowed, cwd) + _far_note(_allowed, cwd, far)
    if unreadable:
        shown = ", ".join(unreadable[:20])
        if len(unreadable) > 20:
            shown += f", ... (+{len(unreadable) - 20} more)"
        unreadable_note += (
            f"\n[WARNING: {len(unreadable)} file(s) could not be read and were "
            f"skipped; any matches there were NOT replaced: {shown}]"
        )

    # Warn about files over the size cap: they were never searched, so a replacement
    # may be partial and a "No matches" answer does not cover them.
    oversized_note = ""
    if oversized:
        shown = ", ".join(oversized[:20])
        if len(oversized) > 20:
            shown += f", ... (+{len(oversized) - 20} more)"
        oversized_note = (
            f"\n[WARNING: {len(oversized)} file(s) over the {size_cap}-byte size cap "
            f"(coder_grep_max_file_bytes) were skipped; any matches there were NOT "
            f"replaced: {shown}]"
        )

    if guarded:
        shown = ", ".join(guarded[:20])
        if len(guarded) > 20:
            shown += f", ... (+{len(guarded) - 20} more)"
        unreadable_note += (
            f"\n[not searched, localm's own keys or settings: {shown}]")

    if binary:
        unreadable_note += f"\n[not changed, no text files: {', '.join(binary[:20])}]"

    locked_note = ""
    if locked:
        shown = ", ".join(locked[:20])
        if len(locked) > 20:
            shown += f", ... (+{len(locked) - 20} more)"
        locked_note = (
            f"\n[NOT replaced in {len(locked)} matching file(s): "
            f"{RESTRICTED_UNWRITABLE_MESSAGE}: {shown}]"
        )
    if memory_locked:
        locked_note += (
            f"\n[NOT replaced in {', '.join(memory_locked[:20])}: "
            f"{RESTRICTED_CONFIGURED_MEMORY_MESSAGE}]")

    if not changes:
        if binary:
            return ToolResult.error(f"search_replace changed nothing.{unreadable_note}{locked_note}{oversized_note}")
        if locked or memory_locked:
            return ToolResult.error(
                f"search_replace changed nothing.{locked_note}{oversized_note}{unreadable_note}")
        if unchanged:
            return ToolResult.error(
                "search_replace changed nothing: the replacement gives the same text "
                f"as the matches in {', '.join(unchanged[:20])}"
                f"{oversized_note}{unreadable_note}")
        return ToolResult.success(
            f"No matches for pattern '{pattern}'.{oversized_note}{unreadable_note}",
            summary="search_replace - 0 matches", outcome=NOTHING,
        )

    total = sum(n for _, _, _, n, _ in changes)
    summary_lines = [
        f"  {rel}  ({n} match{'es' if n != 1 else ''})"
        for _, rel, _, n, _ in changes
    ]
    report = "\n".join(summary_lines)
    joins_note = "".join("\n" + j for j in joins[:_SEARCH_REPLACE_NOTE_FILES])
    if len(joins) > _SEARCH_REPLACE_NOTE_FILES:
        joins_note += (f"\n[line breaks] {len(joins) - _SEARCH_REPLACE_NOTE_FILES} more "
                       "file(s) had lines joined; read them before editing.")

    if dry_run:
        # Same (path, old_bytes, new_text) shape as the real-apply return below, built
        # from the same matching pass, so a dry run reports the same file set an apply
        # would write.
        return ToolResult.success(
            f"[dry-run] Would replace {total} match(es) in {len(changes)} file(s):\n{report}{joins_note}{locked_note}{oversized_note}{unreadable_note}",
            summary=f"[dry-run] {total} replacement(s) in {len(changes)} file(s)",
            outcome=DONE, why=because("would_change", n=total, files=len(changes)),
            unread=tuple(unreadable),
            changes=[(str(rel), old_bytes, new_text)
                    for _, rel, new_text, _, old_bytes in changes],
        )

    written: list[str] = []
    applied: list[tuple[str, bytes, str]] = []  # files actually written, for changes=
    for fp, rel, new_text, _, old_bytes in changes:
        try:
            _write_keeping_eol(fp, cast(textfile.TextFile, textfile.load(old_bytes)), new_text)
        except Exception as e:
            # A file whose own write failed and could not be put back is
            # modified: it is reported and tracked for undo like the files
            # written before it.
            kept: list[tuple[str, bytes, str]] = (
                [(str(rel), old_bytes, new_text)] if isinstance(e, IncompleteWrite) else [])
            not_back: list[str] = [f"{rel}: {e}"] if kept else []
            for (done_fp, done_rel, _t, _n, done_old), done in zip(
                    changes, applied, strict=False):
                try:
                    replace_file(done_fp, done_old)
                except OSError as back:
                    kept.append(done)
                    not_back.append(f"{done_rel}: {back}")
            if not kept:
                return ToolResult.error(
                    f"search_replace {_NO_FILE_CHANGED}could not write {rel}: {e}")
            return ToolResult.error(
                f"Failed to write {rel}: {e}\n"
                f"[PARTIAL APPLY: {len(kept)} of {len(changes)} file(s) are modified "
                "and could not be put back]\n"
                f"Modified: {', '.join(r for r, _, _ in kept)}\n"
                f"Not put back: {'; '.join(not_back)}",
                changes=kept,
            )
        written.append(str(rel))
        applied.append((str(rel), old_bytes, new_text))

    warnings: list[str] = []
    syntax_ok: dict[Path, Optional[str]] = {}
    notes: list[str] = []
    edits: list[tuple[Path, str, str]] = []
    for fp, rel, new_text, _, old_bytes in changes:
        before = textfile.line_feeds(textfile.decode(old_bytes))
        edits.append((fp, before, new_text))
        warn = _syntax_warning(fp, None if fp in joined_files else before,
                               new_text, "edit", rel)
        if warn:
            warnings.append(f"{rel}: {warn}")
        else:
            syntax_ok[fp] = before
        note = _changed_lines_note(rel, before, new_text)
        if note:
            notes.append(note)
    shown_notes = notes[:_SEARCH_REPLACE_NOTE_FILES]
    if len(notes) > len(shown_notes):
        shown_notes.append(f"(the changed lines of {len(notes) - len(shown_notes)} "
                           "more file(s) are not shown; read them before editing)")
    left_out = f"{joins_note}{locked_note}{oversized_note}{unreadable_note}"
    output = f"Replaced {total} match(es) in {len(changes)} file(s):\n{report}{left_out}"
    if shown_notes:
        output += "\n" + "\n".join(shown_notes)
    summary = f"search_replace: {total} replacement(s) in {len(changes)} file(s)"
    result = ToolResult.success(output, summary=summary, changes=applied,
                                shown=left_out.strip())
    if warnings:
        result = result.noted("\n\n[syntax check] " + "\n[syntax check] ".join(warnings),
                              "syntax error", because("syntax_error"))
    result = _with_diagnostics(result, cwd, syntax_ok, _restricted)
    return _with_test_shrink(_with_cut_notes(result, edits), edits)
