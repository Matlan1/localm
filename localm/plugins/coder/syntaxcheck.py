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
its note says the code may be valid. For Java, C and C++ with the project's
compiler installed and a release or standard known, ``versioncheck`` first
reports what only the project's own release or standard rejects.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from localm.config import user_command_env
from localm.debuglog import logger

from .toolchains import LanguageContext, PythonJudge, active_context

TOOL_TIMEOUT_S = 10.0
MAX_TREE_SITTER_BYTES = 2 * 1024 * 1024
_NOTE_ERRORS = 3
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_OWN = f"{sys.version_info[0]}.{sys.version_info[1]}"

# Extension -> (tree-sitter grammar key, language name).
_GRAMMARS = {
    ".java": ("java", "java"), ".c": ("c", "c"), ".h": ("c", "c"),
    ".cpp": ("cpp", "cpp"), ".cc": ("cpp", "cpp"), ".cxx": ("cpp", "cpp"),
    ".hpp": ("cpp", "cpp"), ".hh": ("cpp", "cpp"), ".hxx": ("cpp", "cpp"),
    ".cs": ("csharp", "csharp"), ".ts": ("typescript", "typescript"),
    ".mts": ("typescript", "typescript"), ".cts": ("typescript", "typescript"),
    ".tsx": ("tsx", "typescript"), ".js": ("javascript", "javascript"),
    ".mjs": ("javascript", "javascript"), ".cjs": ("javascript", "javascript"),
    ".jsx": ("javascript", "javascript"), ".go": ("go", "go"), ".rs": ("rust", "rust"),
    ".py": ("python", "python"),
    ".kt": ("kotlin", "kotlin"), ".kts": ("kotlin", "kotlin"),
    ".php": ("php", "php"), ".rb": ("ruby", "ruby"), ".rake": ("ruby", "ruby"),
    ".gemspec": ("ruby", "ruby"), ".swift": ("swift", "swift"),
    ".scala": ("scala", "scala"),
}

# The extensions :func:`other_syntax_note` and the Python checks look at.
CHECKED_SUFFIXES = frozenset(_GRAMMARS)

_DISPLAY = {"java": "Java", "c": "C", "cpp": "C++", "csharp": "C#",
            "typescript": "TypeScript", "tsx": "TypeScript (TSX)",
            "javascript": "JavaScript", "go": "Go", "rust": "Rust", "python": "Python",
            "kotlin": "Kotlin", "php": "PHP", "ruby": "Ruby", "swift": "Swift",
            "scala": "Scala"}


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


def python_fallback_note(path: Path, text: str, judge: PythonJudge) -> Optional[str]:
    """For a fallback judge (no interpreter of the project's version): what the
    tree-sitter Python grammar, then localm's own Python, report about *text*,
    as a note that never orders a rewrite; None when both parse it."""
    target = judge.target or "the project's version"
    found = _tree_sitter_errors("python", text)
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
                    "not rewrite code that works. The tree-sitter parser is not "
                    "available, so this was not checked against the newest Python "
                    "grammar and the change was not refused.")
        except (ValueError, RecursionError, MemoryError):
            return None
    return None


# --------------------------------------------------------------------------- #
#  tree-sitter                                                                  #
# --------------------------------------------------------------------------- #

_parsers: dict[str, Any] = {}
_parsers_lock = threading.Lock()
# The grammars that failed to load, with the reason.
_load_errors: dict[str, str] = {}


def _grammar(key: str):
    """The tree-sitter ``Language`` for *key*; raises ImportError when the
    package is not installed."""
    if key == "java":
        import tree_sitter_java as m
        return m.language()
    if key == "c":
        import tree_sitter_c as m
        return m.language()
    if key == "cpp":
        import tree_sitter_cpp as m
        return m.language()
    if key == "csharp":
        import tree_sitter_c_sharp as m
        return m.language()
    if key == "typescript":
        import tree_sitter_typescript as typescript_grammar
        return typescript_grammar.language_typescript()
    if key == "tsx":
        import tree_sitter_typescript as typescript_grammar
        return typescript_grammar.language_tsx()
    if key == "javascript":
        import tree_sitter_javascript as m
        return m.language()
    if key == "go":
        import tree_sitter_go as m
        return m.language()
    if key == "rust":
        import tree_sitter_rust as m
        return m.language()
    if key == "python":
        import tree_sitter_python as m
        return m.language()
    if key == "kotlin":
        import tree_sitter_kotlin as m
        return m.language()
    if key == "php":
        import tree_sitter_php as m
        return m.language_php()
    if key == "ruby":
        import tree_sitter_ruby as m
        return m.language()
    if key == "swift":
        import tree_sitter_swift as m
        return m.language()
    if key == "scala":
        import tree_sitter_scala as m
        return m.language()
    raise ImportError(f"no tree-sitter grammar for {key}")


def tree_sitter_available(key: str = "python") -> bool:
    """True when the tree-sitter grammar *key* can be loaded."""
    return _parser(key) is not None


def tree_sitter_problem() -> Optional[str]:
    """Why the tree-sitter Python grammar cannot be loaded, with what stops
    working; None when it loads."""
    if _parser("python") is not None:
        return None
    return (f"tree-sitter cannot be loaded ({_load_errors.get('python', 'unknown error')}): "
            + _LOST["python"])


# What stops working when a grammar cannot be loaded.
_LOST = {
    "python": ("a Python edit that neither an interpreter of the project's version nor "
               "localm's own Python can parse is no longer refused when no such "
               "interpreter is installed, and the newest-grammar note is gone"),
}


def _lost(key: str) -> str:
    return _LOST.get(key, f"{key} files get no syntax note after an edit")


def _parser(key: str):
    """A tree-sitter parser for the grammar *key*, or None when tree-sitter or
    the grammar cannot be loaded (logged once per grammar as a warning that
    names what stops working)."""
    with _parsers_lock:
        if key in _parsers:
            return _parsers[key]
        try:
            import tree_sitter
            parser = tree_sitter.Parser(tree_sitter.Language(_grammar(key)))
        except (ImportError, OSError, ValueError, TypeError) as e:
            _load_errors[key] = f"{type(e).__name__}: {e}"
            logger.warning("syntax check: the tree-sitter grammar for %s cannot be loaded "
                           "(%s): %s. Reinstall localm to restore it.", key,
                           _load_errors[key], _lost(key))
            parser = None
        _parsers[key] = parser
        return parser


@dataclass(frozen=True)
class _Error:
    line: int        # 1-based
    column: int      # 0-based
    missing: str     # the token the parser inserted, "" for an ERROR node


def _tree_sitter_errors(key: str, text: str) -> Optional[list[_Error]]:
    """Up to ``_NOTE_ERRORS`` errors the tree-sitter grammar *key* finds in
    *text*, in file order; [] when it parses; None when no parser is available
    or the text is too large to check."""
    data = text.encode("utf-8", "replace")
    if len(data) > MAX_TREE_SITTER_BYTES:
        return None
    parser = _parser(key)
    if parser is None:
        return None
    with _parsers_lock:
        tree = parser.parse(data)
    root = tree.root_node
    if not root.has_error:
        return []
    found: list[_Error] = []
    stack = [root]
    while stack and len(found) < _NOTE_ERRORS:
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

_TOOL_ERROR_RE = re.compile(r"(?:<standard input>|<stdin>):(\d+):(\d+):?\s*(.*)")


def _run_formatter(argv: list[str], text: str) -> tuple[Optional[str], Optional[int]]:
    """``(error message, line)`` from a parse-only formatter run on *text* via
    stdin; ``(None, None)`` when it parsed. Raises OSError when it could not
    run or failed without naming a line of *text* (an option it does not
    accept), ``subprocess.TimeoutExpired`` when it did not finish."""
    done = subprocess.run(argv, input=text.encode("utf-8"), capture_output=True,
                          timeout=TOOL_TIMEOUT_S, creationflags=_NO_WINDOW,
                          cwd=os.path.dirname(argv[0]) or None, check=False,
                          env=user_command_env())
    if done.returncode == 0:
        return None, None
    err = (done.stderr or b"").decode("utf-8", "replace")
    m = _TOOL_ERROR_RE.search(err)
    if m:
        message = m.group(3).strip()
        if not message:
            before = err[:m.start()].strip().splitlines()
            message = before[-1].removeprefix("error:").strip() if before else "syntax error"
        return message, int(m.group(1))
    first = next((ln.strip() for ln in err.splitlines() if ln.strip()), "")
    raise OSError(f"exit {done.returncode} with no error location: "
                  f"{first[:200] or 'no message'}")


_RUST_EDITIONS = ("2015", "2018", "2021", "2024")


def _toolchain_note(language: str, path: Path, text: str,
                    ctx: LanguageContext) -> Optional[str]:
    """The note from Go's ``gofmt -e`` or Rust's ``rustfmt``, "" when it parsed,
    None when the tool is not available (the caller falls back to tree-sitter)."""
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
        message, line = _run_formatter(argv, text)
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.debug("syntax check: %s could not run (%s); using tree-sitter", tool, e)
        return None
    if message is None:
        return ""
    return f"{tool} reports a syntax error in {path.name}: line {line}: {message}"


# --------------------------------------------------------------------------- #
#  The note for non-Python files                                                #
# --------------------------------------------------------------------------- #

def other_syntax_note(path: Path, text: str,
                      ctx: Optional[LanguageContext] = None) -> Optional[str]:
    """A ``[syntax check]`` note for a written non-Python source file whose
    text does not parse, or None (it parses, the extension is not one checked,
    or no checker is available). Never raises; never refuses anything."""
    suffix = path.suffix.lower()
    entry = _GRAMMARS.get(suffix)
    if entry is None or suffix == ".py":
        return None
    key, language = entry
    ctx = ctx if ctx is not None else active_context()
    if suffix == ".h" and ctx is not None and ctx.language("cpp", path) is not None:
        key, language = "cpp", "cpp"
    try:
        if ctx is not None:
            note = _toolchain_note(language, path, text, ctx)
            if note is not None:
                return f"[syntax check] {note}" if note else None
            if language in ("java", "c", "cpp"):
                from .versioncheck import version_note
                note = version_note(language, path, text, ctx)
                if note:
                    return note
        errors = _tree_sitter_errors(key, text)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("syntax check of %s failed: %s", path.name, e)
        return None
    if not errors:
        return None
    return (f"[syntax check] the tree-sitter {_DISPLAY.get(key, key)} parser reports "
            f"{_describe_errors(errors, text)} in {path.name}. If this is valid code "
            "(a macro, or syntax newer than the parser), leave it as it is.")
