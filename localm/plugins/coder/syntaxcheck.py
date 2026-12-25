# SPDX-License-Identifier: AGPL-3.0-or-later
"""Syntax checks by the project's language and version.

Python goes to the interpreter :meth:`LanguageContext.python_judge` picks:
localm's own (in-process) when it is the project's version or one the project
supports, else a long-lived checker on the machine's interpreter of that
version (``pycheck``). With no such interpreter, Python files get notes only:
the tree-sitter parser's, then localm's own Python's, worded so they never
order a rewrite.

Other languages get a note, never a refusal: ``gofmt -e`` for Go and
``rustfmt`` for Rust when installed (parse only, nothing built or run), else
the tree-sitter parser for Java, C, C++, C#, TypeScript, JavaScript, Go, Rust,
Kotlin, PHP, Ruby, Swift and Scala. tree-sitter knows only the newest grammar and mis-parses some macros, so
its note says the code may be valid. A note names only
what the text before the edit did not have. For Java, C and C++ with the project's
compiler installed and a release or standard known, ``versioncheck`` first
reports what only the project's own release or standard rejects.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from localm.config import user_command_env
from localm.debuglog import logger

from . import grammars, languages
from .toolchains import LanguageContext, PythonJudge, active_context
from .uses import parsed
from .versioncheck import MAPPED_MAX, line_map, new_errors, not_there, version_note

TOOL_TIMEOUT_S = 10.0
MAX_TREE_SITTER_BYTES = 2 * 1024 * 1024
_NOTE_ERRORS = 3
_COMPARED = 2000        # errors of a file that are compared with those it had
_COMPARE_S = 2.0        # for finding what the parser left out
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_OWN = f"{sys.version_info[0]}.{sys.version_info[1]}"

# Extension -> (tree-sitter grammar key, language name).
_GRAMMARS = languages.grammars("syntax")

# The extensions :func:`other_syntax_note` and the Python checks look at.
CHECKED_SUFFIXES = frozenset(_GRAMMARS)

_DISPLAY = languages.grammar_names()


# --------------------------------------------------------------------------- #
#  Python                                                                       #
# --------------------------------------------------------------------------- #

def current_python_judge(ctx: Optional[LanguageContext] = None,
                         path=None) -> PythonJudge:
    """The judge for the ``.py`` file *path* (the project folder when None) of
    the active session (*ctx* or the active context); outside a session,
    localm's own Python with refusals as before."""
    ctx = ctx if ctx is not None else active_context()
    if ctx is None:
        return PythonJudge("supported", None, "")
    try:
        return ctx.python_judge(path)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("syntax check: could not pick the Python to check with (%s); "
                       "using localm's own", e)
        return PythonJudge("supported", None, "")


def compile_python(text: str, name: str = "<syntax check>",
                   judge: Optional[PythonJudge] = None) -> None:
    """Compile *text* as the judge's Python would. Returns when it compiles;
    raises ``SyntaxError`` (or ``ValueError``, ``RecursionError``,
    ``MemoryError`` from an in-process compile) otherwise, and
    ``pycheck.CheckUnavailable`` (a ``ValueError``) when the judge's
    interpreter gave no answer.

    A fallback judge compiles in-process; callers must not let a fallback
    judge's error refuse anything (``PythonJudge.refuses``)."""
    judge = judge if judge is not None else current_python_judge()
    tool = judge.interpreter
    if tool is not None:
        from .pycheck import compile_with
        compile_with(tool.path, tool.minor()[0], text, name)
        return
    compile(text, name, "exec")


def _compile_stage_error(text: str, name: str) -> Optional[str]:
    """The error localm's own Python's compiler (not its parser) reports for
    *text*: ``return`` or ``break`` outside their scope, a bad assignment
    target. None when it compiles, or when localm's parser cannot read *text*
    (newer syntax, which only the project's version may judge)."""
    import ast
    try:
        tree = ast.parse(text, name)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    try:
        compile(tree, name, "exec")
    except SyntaxError as e:
        return str(e)
    except (ValueError, RecursionError, MemoryError):
        return None
    return None


def python_fallback_error(text: str, name: str = "<syntax check>") -> Optional[str]:
    """The syntax error a fallback judge still refuses: when both the
    tree-sitter Python grammar (newest Python syntax) and localm's own Python
    fail to parse *text*, localm's error message; when tree-sitter parses it,
    an error of localm's compiler (:func:`_compile_stage_error`); None when
    neither applies or tree-sitter is not available."""
    found = _tree_sitter_errors("python", text)
    if found is None:
        return None
    if not found:
        return _compile_stage_error(text, name)
    try:
        compile(text, name, "exec")
    except SyntaxError as e:
        return str(e)
    except (ValueError, RecursionError, MemoryError):
        return None
    return None


def python_fallback_note(path: Path, text: str, judge: PythonJudge, before: Optional[str] = None) -> Optional[str]:
    """For a fallback judge (no interpreter of the project's version): what the
    tree-sitter Python grammar, then localm's own Python, report about *text*,
    as a note that never orders a rewrite; None without an error that *before* had not."""
    target = judge.target or "the project's version"
    found = _new_tree_errors("python", text, before)
    if found == []:
        error = _compile_stage_error(text, str(path.name))
        return (f"Python {target} could not be checked here ({judge.reason}). "
                f"localm's own Python {_OWN} reports {error}.") if error else None
    if found:
        return (f"Python {target} could not be checked here ({judge.reason}). The "
                f"tree-sitter parser (newest Python grammar) reports "
                f"{_describe_errors(found, text)}. If this is valid Python {target}, "
                "leave it as it is.")
    if found is None:
        try:
            compile(text, str(path.name), "exec")
            return None
        except SyntaxError as e:
            return (f"Python {target} could not be checked here ({judge.reason}). "
                    f"localm's own Python {_OWN} could not parse line {e.lineno}: "
                    f"{e.msg}. Python {target} may accept it: check that line, and do "
                    "not rewrite code that works. The tree-sitter parser gave no "
                    "answer, so this was not checked against the newest Python "
                    "grammar and the change was not refused.")
        except (ValueError, RecursionError, MemoryError):
            return None
    return None


# --------------------------------------------------------------------------- #
#  tree-sitter                                                                  #
# --------------------------------------------------------------------------- #

def tree_sitter_problem() -> Optional[str]:
    """Which tree-sitter grammars cannot be loaded and why, with what stops
    working; None when all load."""
    broken = [key for key in _DISPLAY if grammars.language(key) is None]
    if not broken:
        return None
    return "tree-sitter cannot be loaded: " + "; ".join(
        f"{_DISPLAY[key]} ({grammars.load_error(key)}): {grammars.lost(key)}" for key in broken)


@dataclass(frozen=True)
class _Error:
    line: int        # 1-based
    column: int      # 0-based
    missing: str     # the token the parser inserted, "" for an ERROR node


def _tree_sitter_errors(key: str, text: str, most: int = _NOTE_ERRORS) -> Optional[list[_Error]]:
    """Up to *most* errors the tree-sitter grammar *key* finds in
    *text*, in file order; [] when it parses; None when no parser is available,
    the text is too large to check or reading it took too long."""
    data = text.encode("utf-8", "replace")
    if len(data) > MAX_TREE_SITTER_BYTES:
        return None
    try:
        tree = grammars.parse(key, data)
    except TimeoutError as e:
        logger.info("syntax check: no answer from the tree-sitter %s parser: %s", key, e)
        return None
    if tree is None:
        return None
    root = tree.root_node
    if not root.has_error:
        return []
    found: list[_Error] = []
    stack = [root]
    while stack and len(found) < most:
        node = stack.pop()
        if node.is_missing:
            found.append(_Error(node.start_point.row + 1, node.start_point.column,
                                node.type or "token"))
            continue
        if node.is_error:
            found.append(_Error(node.start_point.row + 1, node.start_point.column, ""))
            continue
        children = [c for c in node.children if c.has_error or c.is_missing]
        stack.extend(reversed(children))
    if not found:
        found.append(_Error(root.start_point.row + 1, 0, ""))
    return sorted(found, key=lambda e: (e.line, e.column))


def _new_tree_errors(key: str, text: str, before: Optional[str]) -> Optional[list[_Error]]:
    """:func:`_tree_sitter_errors` of *text* that *before* did not have, by their place: those at a line the edit wrote, at the
    line behind one, on both sides of lines it took out, and at the end of the file. Without one, the lines it wrote that the
    grammar does not read beside one it read before, else, when there are fewer lines now, those it read before and reads no
    more. No line is named when comparing takes too long or too much was written."""
    errors = _tree_sitter_errors(key, text, _COMPARED)
    had = _tree_sitter_errors(key, before, _COMPARED) if errors and before else []
    if had is None or len(had) == _COMPARED:
        return []
    if not errors or not had:
        return errors and errors[:_NOTE_ERRORS]
    old, new = (before or "").split("\n"), text.split("\n")
    same, rows = line_map(old, new), range(len(new))

    def indent(line: str) -> int:
        return len(line) - len(line.lstrip())

    def said(found: list[_Error], lines: list[str]) -> list[tuple[int, str]]:
        return [(e.line, e.missing or f"at {e.column - indent(lines[e.line - 1])}") for e in found]
    fresh = [errors[n] for n in not_there(said(errors, new), said(had, old), old, new, same)]

    def beside(row: int, among: list[int]) -> list[int]:
        """The last of the rows *among* before *row* and the first from it on."""
        at = bisect_left(among, row)
        return among[max(at - 1, 0):at + 1]
    said_rows = [row for row in rows if new[row].strip()]
    written = [row for row in rows if row not in same]
    gaps = [row for row in rows if row in same and (row - 1 in same or not row) and same[row] != same.get(row - 1, -1) + 1]
    near = {*written, *said_rows[-1:], *(at for row in written for at in beside(row + 1, said_rows) if at > row),
            *(at for row in gaps for at in beside(row, said_rows))}
    told = [e for e in fresh if e.line - 1 in near or e.line > len(new) - 1]
    if told or len(old) + len(new) - 2 * len(same) > MAPPED_MAX:
        return told[:_NOTE_ERRORS]
    end = time.monotonic() + _COMPARE_S
    try:
        now, was = (parsed(key, source.encode("utf-8", "replace"), lambda: time.monotonic() > end, _COMPARE_S)[1] for source in (text, before or ""))
    except TimeoutError:
        return []
    kept, dark = [row for row in said_rows if row in same], [row for row in said_rows if row in now]
    moved = {old[row].strip() for row in was - set(same.values())}
    # Behind the last kept line, when that held an error itself, begins a line that is not indented more.
    behind = kept[-1] if kept and same[kept[-1]] in {e.line - 1 for e in had} else len(new)
    lost = [row for row in dark if row not in same and new[row].strip() not in moved and (
        any(same[at] not in was for at in beside(row, kept)) or row > behind and indent(new[row]) <= indent(new[behind]))] or [
        row for row in dark if len(new) < len(old) and row in same and same[row] not in was]
    return [_Error(row + 1, 0, "") for row in lost[:_NOTE_ERRORS]]


def _describe_errors(errors: list[_Error], text: str) -> str:
    lines = text.split("\n")
    parts = []
    for err in errors:
        shown = lines[err.line - 1].strip() if 1 <= err.line <= len(lines) else ""
        shown = shown if len(shown) <= 100 else shown[:97] + "..."
        what = f"a missing `{err.missing}`" if err.missing else "unexpected text"
        parts.append(f"{what} at line {err.line} (`{shown}`)")
    return "; ".join(parts)


# --------------------------------------------------------------------------- #
#  gofmt and rustfmt                                                            #
# --------------------------------------------------------------------------- #

_GO_FILE = "check.go"
_TOOL_ERROR_RE = re.compile(rf"(?:-->\s*)?(?:<stdin>|\b{re.escape(_GO_FILE)}):(\d+):(\d+):?[ \t]*(.*)")


def _run_formatter(argv: list[str], text: str) -> list[tuple[int, str]]:
    """``(line, message)`` of each error that a parse-only formatter reports in *text*, [] when it parsed. gofmt
    (``-e`` at the end) gets a file: on stdin it accepts a piece of one. Raises OSError when it could not
    run or failed without naming a line of *text* (an option it does not
    accept), ``subprocess.TimeoutExpired`` when it did not finish."""
    with tempfile.TemporaryDirectory(prefix="localm-syntax-") as folder:
        if argv[-1] == "-e":
            (Path(folder) / _GO_FILE).write_text(text, encoding="utf-8", newline="")
            argv = [*argv, str(Path(folder) / _GO_FILE)]
        done = subprocess.run(argv, input=text.encode("utf-8"), capture_output=True, timeout=TOOL_TIMEOUT_S,
                              creationflags=_NO_WINDOW, cwd=os.path.dirname(argv[0]) or None, check=False,
                              env=user_command_env())
    if done.returncode == 0:
        return []
    err = (done.stderr or b"").decode("utf-8", "replace")
    found = []
    for m in _TOOL_ERROR_RE.finditer(err):
        above = err[:m.start()].strip().splitlines()
        found.append((int(m.group(1)), m.group(3).strip() or (
            above[-1].removeprefix("error:").strip() if above else "syntax error")))
    if found:
        return found
    first = next((ln.strip() for ln in err.splitlines() if ln.strip()), "")
    raise OSError(f"exit {done.returncode} with no error location: "
                  f"{first[:200] or 'no message'}")


_RUST_EDITIONS = ("2015", "2018", "2021", "2024")


def _toolchain_note(language: str, path: Path, text: str,
                    ctx: LanguageContext, before: Optional[str] = None) -> Optional[str]:
    """The note from Go's ``gofmt -e`` or Rust's ``rustfmt``, "" when it reports nothing that
    *before* did not have, None when the tool is not available (the caller falls back to tree-sitter)."""
    if language == "go":
        exe = ctx.tool("go", "gofmt", path)
        argv = [exe, "-e"] if exe else None
        tool = "gofmt"
    elif language == "rust":
        exe = ctx.tool("rust", "rustfmt", path)
        lang = ctx.language("rust", path)
        edition = (lang.version if lang is not None and lang.version in _RUST_EDITIONS
                   else "2021")
        argv = [exe, "--edition", edition, "--emit", "stdout"] if exe else None
        tool = "rustfmt"
    else:
        return None
    if argv is None:
        return None
    try:
        errors = new_errors(_run_formatter(argv, text), text, before, lambda old: _run_formatter(argv, old))
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.debug("syntax check: %s could not run (%s); using tree-sitter", tool, e)
        return None
    if not errors:
        return ""
    return f"{tool} reports a syntax error in {path.name}: " + "; ".join(
        f"line {line}: {message}" for line, message in errors[:_NOTE_ERRORS])


# --------------------------------------------------------------------------- #
#  The note for non-Python files                                                #
# --------------------------------------------------------------------------- #

def other_syntax_note(path: Path, text: str,
                      ctx: Optional[LanguageContext] = None, before: Optional[str] = None) -> Optional[str]:
    """A ``[syntax check]`` note for a written non-Python source file whose
    text does not parse, or None (it parses, the text *before* had the same errors,
    the extension is not one checked, or no checker is available). Never raises; never refuses anything."""
    suffix = path.suffix.lower()
    entry = _GRAMMARS.get(suffix)
    if entry is None or suffix == ".py" or not before and (lang := languages.of_file(path.name)) and lang.only_changes:
        return None
    key, language = entry
    ctx = ctx if ctx is not None else active_context()
    if suffix == ".h" and ctx is not None and ctx.language("cpp", path) is not None:
        key, language = "cpp", "cpp"
    try:
        if ctx is not None:
            note = _toolchain_note(language, path, text, ctx, before)
            if note is not None:
                return f"[syntax check] {note}" if note else None
            if language in ("java", "c", "cpp"):
                note = version_note(language, path, text, ctx, before)
                if note:
                    return note
        errors = _new_tree_errors(key, text, before)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("syntax check of %s failed: %s", path.name, e)
        return None
    if not errors:
        return None
    return (f"[syntax check] the tree-sitter {_DISPLAY.get(key, key)} parser reports "
            f"{_describe_errors(errors, text)} in {path.name}. If this is valid code "
            "(a macro, or syntax newer than the parser), leave it as it is.")
