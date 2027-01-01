# SPDX-License-Identifier: AGPL-3.0-or-later
"""Syntax checks by the project's language and version.

Python goes to the interpreter :meth:`LanguageContext.python_judge` picks:
localm's own (in-process) when it is the project's version or one the project
supports, else a long-lived checker on the machine's interpreter of that
version (``pycheck``). With no such interpreter, Python files get notes only:
the tree-sitter parser's, then localm's own Python's, worded so they never
order a rewrite.

Other languages get a note, never a refusal: ``gofmt -e`` for Go and
``rustfmt`` for Rust, ``php -l`` for PHP and ``ruby -c`` for Ruby when installed (parse only, nothing built or run), else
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
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional

from localm.config import user_command_env
from localm.debuglog import logger

from . import grammars, languages
from .toolchains import LanguageContext, PythonJudge, ToolchainError, _version_tuple, active_context, probe_version
from .versioncheck import line_map, new_errors, not_there, version_note

TOOL_TIMEOUT_S = 10.0
MAX_TREE_SITTER_BYTES = 2 * 1024 * 1024
_NOTE_ERRORS = 3
_COMPARED = 2000        # errors of a file that are compared with those it had
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_OWN = f"{sys.version_info[0]}.{sys.version_info[1]}"

# Extension -> (tree-sitter grammar key, language name).
_GRAMMARS = languages.grammars("syntax")

# The languages whose files their own shell reads without running them.
_SCRIPT_LANGUAGES = ("shell", "powershell")
# The extensions :func:`other_syntax_note` and the Python checks look at.
CHECKED_SUFFIXES = frozenset(_GRAMMARS) | {ending for lang in languages.ALL if lang.name in _SCRIPT_LANGUAGES
                                           for ending in lang.endings}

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
    found, cause = _new_tree_errors("python", text, before)
    if found == []:
        error, old = (_compile_stage_error(one, str(path.name)) or "" for one in (text, before or ""))
        error = "" if re.sub(r"line \d+", "", error) == re.sub(r"line \d+", "", old) else error
        return (f"Python {target} could not be checked here ({judge.reason}). "
                f"localm's own Python {_OWN} reports {error}.") if error else None
    if found:
        return (f"Python {target} could not be checked here ({judge.reason}). "
                f"{cause or 'The '}{'the ' if cause else ''}tree-sitter parser (newest Python grammar) reports "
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


def _new_tree_errors(key: str, text: str, before: Optional[str]) -> tuple[Optional[list[_Error]], str]:
    """:func:`_tree_sitter_errors` of *text* without those that *before* had too, by what is reported and where, whatever the
    indentation is, and the words to put before them when *before* had some."""
    errors = _tree_sitter_errors(key, text, _COMPARED)
    had = _tree_sitter_errors(key, before, _COMPARED) if errors and before else []
    if had is None or len(had) == _COMPARED:
        return [], ""
    if not errors or not had:
        return errors and errors[:_NOTE_ERRORS], ""
    texts = [(before or "").split("\n"), text.split("\n")]
    old, new = ([line.strip() for line in lines] for lines in texts)
    same = line_map(old, new)
    said = [[(e.line, e.missing or str(e.column - len(line) + len(line.lstrip()))) for e in found for line in [lines[e.line - 1]]]
            for found, lines in zip((had, errors), texts, strict=True)]
    fresh = [errors[n] for n in not_there(said[1], said[0], old, new, same)]
    now = {was: row + 1 for row, was in same.items()}
    line = next((f"reported at line {now[e.line - 1]} now" for e in had if e.line - 1 in now), "its line was changed")
    return fresh[:_NOTE_ERRORS], f"this file had a syntax error before this edit ({line}); if that one is repaired, this edit is the cause: "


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


def _started(argv: list[str], text: str, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """The finished run of *argv* with *text* as its input, in the folder of the program and without options for ruby in the environment."""
    env = {name: value for name, value in user_command_env().items() if name not in ("RUBYOPT", "RUBYLIB")}
    return subprocess.run(argv, input=text.encode("utf-8"), capture_output=True, timeout=timeout or TOOL_TIMEOUT_S,
                          creationflags=_NO_WINDOW, cwd=os.path.dirname(argv[0]) or None, check=False, env=env)


def _run_formatter(argv: list[str], text: str) -> list[tuple[int, str]]:
    """``(line, message)`` of each error that a parse-only formatter reports in *text*, [] when it parsed. gofmt
    (``-e`` at the end) gets a file: on stdin it accepts a piece of one. Raises OSError when it could not
    run or failed without naming a line of *text* (an option it does not
    accept), ``subprocess.TimeoutExpired`` when it did not finish."""
    with tempfile.TemporaryDirectory(prefix="localm-syntax-") as folder:
        if argv[-1] == "-e":
            (Path(folder) / _GO_FILE).write_text(text, encoding="utf-8", newline="")
            argv = [*argv, str(Path(folder) / _GO_FILE)]
        done = _started(argv, text)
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


# --------------------------------------------------------------------------- #
#  php -l and ruby -c                                                           #
# --------------------------------------------------------------------------- #

_PHP_ERROR_RE = re.compile(r"^(?:PHP )?(?:Parse|Fatal) error: ++(\S.*)$", re.M)
_RUBY_ERROR_RE = re.compile(r"^(?:[^|\n]*: )?-:(\d+): (.+?)(?: \(SyntaxError\))?$", re.M)
# A line whose options ruby follows also when it only reads the text: with -I and the name of an encoding it runs a file.
_RUBY_START_RE = re.compile(r"^(\ufeff?)#![^\n]*ruby[^\n]*", re.M)
_RUBY_LINE_RE = re.compile(r"^>? *(\d+) \||^ *\| +\^[ ^~]*([^\s^~].*)$", re.M)


def _script_errors(language: str, exe: str, text: str) -> list[tuple[int, str]]:
    """``(line, message)`` of each error that php or ruby, *exe*, reports in *text* without running it, [] when it is good; php
    names only the first one. ruby gets the text as UTF-8 and without the options in its ``#!`` lines. Raises as :func:`_run_formatter` does."""
    done = _started([exe, "-n", "-l"], text) if language == "php" else _started([exe, "-Ku", "-c"], _RUBY_START_RE.sub(r"\1#!ruby", text))
    if done.returncode == 0:
        return []
    said = f"{(done.stdout or b'').decode('utf-8', 'replace')}\n{(done.stderr or b'').decode('utf-8', 'replace')}".replace("\r\n", "\n")
    if language == "php":
        parts = [first.rpartition(" on line ") for first in _PHP_ERROR_RE.findall(said)[:1]]
        found = [(int(line), message.rpartition(" in ")[0]) for message, _, line in parts if line.isdigit()]
    else:
        found, at = [], 0
        for line, message in _RUBY_LINE_RE.findall(said):       # Ruby 3.4 and newer show the text and mark the places in it
            at = int(line) if line else at
            found += [(at, message)] if message else []
        found = found or [(int(line), message) for line, message in _RUBY_ERROR_RE.findall(said) if not message.startswith("warning: ")]
    if not found:
        raise OSError(f"exit {done.returncode} with no error location: {said.strip()[:200] or 'no message'}")
    return found


def _script_note(language: str, path: Path, text: str, ctx: LanguageContext, before: Optional[str]) -> Optional[str]:
    """The note of php or ruby about *text*, "" when it reports nothing that *before* did not have. None when the program is not
    there or older than the version of the project, or when php reported an error in *before*, behind which it does not look."""
    exe = ctx.tool(language, language, path)
    if not exe:
        return None
    try:
        lang = ctx.language(language, path)
        if lang is not None and lang.version and _version_tuple(probe_version(language, exe)) < _version_tuple(lang.version):
            return None
        errors = _script_errors(language, exe, text)
        if language == "php" and errors and before and _script_errors(language, exe, before):
            return None
        errors = new_errors(errors, text, before, lambda old: _script_errors(language, exe, old))
    except (OSError, ToolchainError, subprocess.TimeoutExpired) as e:
        logger.debug("syntax check: %s could not run (%s); using tree-sitter", language, e)
        return None
    return f"{language} reports an error in {path.name}: " + "; ".join(
        f"line {line}: {message}" for line, message in errors[:_NOTE_ERRORS]) if errors else ""


_RUST_EDITIONS = ("2015", "2018", "2021", "2024")


def _toolchain_note(language: str, path: Path, text: str,
                    ctx: LanguageContext, before: Optional[str] = None) -> Optional[str]:
    """The note from Go's ``gofmt -e``, Rust's ``rustfmt``, php or ruby, "" when it reports nothing that
    *before* did not have, None when the tool is not available (the caller falls back to tree-sitter)."""
    if language in ("php", "ruby"):
        return _script_note(language, path, text, ctx, before)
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
#  Shell and PowerShell scripts                                                 #
# --------------------------------------------------------------------------- #

# Variables that make a shell read or change something before the script it is given.
_SHELL_VARIABLES = ("BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS")
# A script that switches extended patterns on or holds one, which the bash grammar does not read.
_EXTGLOB_RE = re.compile(r"\bextglob\b|[?*+@!]\(")
# ``bash: line 3: message`` and ``sh: 3: message``; the line bash shows of the script starts with a backquote.
_SHELL_ERROR_RE = re.compile(r"^.*?: (?:line )?(\d+): (?!`)(.+)$", re.M)
# Text that is not given to PowerShell's parser, which looks the named modules up while it reads.
_PS_MODULES_RE = re.compile(r"(?i)\busing(?![ \t]+namespace\b)[\s`]*(?:<#|module\b|assembly\b)|\bImport-DscResource\b")
# A configuration statement, looked for outside block comments.
_PS_CONFIGURATION_RE = re.compile(r"(?i)(?:^|[;{}\n])[^\S\n]*+configuration\s+[\w$'\"]")
# A quoted text, kept as group 1, or a comment; the first of them that begins takes what it holds.
_PS_COMMENT_RE = re.compile(r"""(?s)('(?:[^']++|'')*+'?|"(?:[^"`]++|`.|"")*+"?)|<#(?:[^#]++|#(?!>))*+(?:#>|$)|#[^\n]*+""")
# Where Windows PowerShell 5.1 reports one of these, the script uses syntax that only PowerShell 7 has.
_PS_SEVEN_TOKENS = ("??", "??=", "?", "&&", "||")
# PowerShell takes long to start the first time.
_PS_TIMEOUT_S = 60.0
_PS_PARSE = ("[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
             "$tokens = $null; $errors = $null; "
             "[void][System.Management.Automation.Language.Parser]::ParseInput([Console]::In.ReadToEnd(), [ref]$tokens, "
             "[ref]$errors); foreach ($e in $errors) { \"$($e.Extent.StartLineNumber)`t$($e.ErrorId)`t$($e.Extent.Text -replace '\\s', ' ')`t"
             "$($e.Message -replace '\\s+', ' ')\" }; 'read'")


def _shell_program(path: Path, program: str, ctx: LanguageContext) -> Optional[str]:
    """``bash`` or ``sh`` to read a script with, None without it. On Windows only the one of Git for Windows."""
    if sys.platform != "win32":
        return ctx.tool("shell", program, path)
    git = ctx.tool("shell", "git", path)
    return next((str(folder / "bin" / f"{program}.exe") for folder in (Path(git).parents[:3] if git else ())
                 if (folder / "bin" / f"{program}.exe").is_file()), None)


def _shell_errors(program: str, exe: str, text: str) -> list[tuple[int, str]]:
    """``(line, message)`` of what ``bash -n`` or ``sh -n``, *exe* as *program* says, reports in *text*: its syntax error, and a
    here-document that does not end. Where bash reports something, what it reports with extended patterns switched on. Raises
    as :func:`_shell_read` does."""
    found = _shell_read(exe, ["-n"], text)
    if found and program == "bash":
        return _shell_read(exe, ["-O", "extglob", "-n"], text)
    return found


def _shell_read(exe: str, options: list[str], text: str) -> list[tuple[int, str]]:
    """``(line, message)`` of each report of the shell *exe*, run with *options* on *text*, without the line numbers a message
    holds itself. Raises OSError when it failed without naming a line, ``subprocess.TimeoutExpired``."""
    env = {name: value for name, value in user_command_env().items() if name.upper() not in _SHELL_VARIABLES}
    env["LC_ALL"] = "C"      # the messages in English, as they are read here
    done = subprocess.run([exe, *options], input=text.encode("utf-8"), capture_output=True, timeout=TOOL_TIMEOUT_S,
                          creationflags=_NO_WINDOW, cwd=os.path.dirname(exe) or None, check=False, env=env)
    said = (done.stderr or b"").decode("utf-8", "replace").replace("\r\n", "\n")
    found = [(int(line), re.sub(r" (?:on|at) line \d+", "", message)) for line, message in _SHELL_ERROR_RE.findall(said)
             if done.returncode or message.startswith("warning: here-document")]
    if done.returncode and not found:
        raise OSError(f"exit {done.returncode} with no error location: {said.strip()[:200] or 'no message'}")
    return found


def _powershell_errors(exe: str, older: bool, text: str) -> list[tuple[int, str]]:
    """``(line, message)`` of each error that the parser of the PowerShell *exe* reports in *text* without running it, without
    the types it does not find, which another file may declare. [] for a text that *older*, Windows PowerShell 5.1, cannot
    judge. Raises OSError when it did not read the text, ``subprocess.TimeoutExpired``."""
    done = _started([exe, "-NoProfile", "-NonInteractive", "-Command", _PS_PARSE], text.removeprefix("\ufeff"), _PS_TIMEOUT_S)
    said = (done.stdout or b"").decode("utf-8", "replace").replace("\r\n", "\n").strip().split("\n")
    if said[-1] != "read":
        raise OSError(f"exit {done.returncode}: {(done.stderr or b'').decode('utf-8', 'replace').strip()[:200] or 'no message'}")
    errors = [parts for entry in said[:-1] if len(parts := entry.split("\t", 3)) == 4 and parts[0].isdigit()]
    lines = text.split("\n")
    if older and any(found in _PS_SEVEN_TOKENS or found.startswith(("?.", "?[")) or kind == "AmpersandNotAllowed"
                     or kind == "EmptyPipeElement" and lines[int(line) - 1].lstrip().startswith("|")
                     and int(line) > 1 and lines[int(line) - 2].strip()
                     for line, kind, found, _ in errors):
        return []
    return [(int(line), message) for line, kind, _, message in errors if not kind.endswith("TypeNotFound")]


def _script_file_note(language: str, path: Path, text: str, ctx: Optional[LanguageContext],
                      before: Optional[str]) -> Optional[str]:
    """The ``[syntax check]`` note for a written shell or PowerShell script that its shell does not read, None when it reads it,
    the text *before* had the same errors, or nothing can judge it: no shell, a restricted session, a shell of another kind,
    a ``.bats`` file with extended patterns, PowerShell text that names modules to load or is a configuration, or PowerShell 7
    syntax where only 5.1 is. A ``.bats`` file is read with the bash
    grammar."""
    try:
        if language == "powershell":
            if ctx is None or _PS_MODULES_RE.search(text):
                return None
            if _PS_CONFIGURATION_RE.search(_PS_COMMENT_RE.sub(lambda found: found[1] or " ", text)):
                return None
            exe = ctx.tool("powershell", "pwsh", path)
            older = not exe and sys.platform == "win32"
            if older:
                exe = ctx.tool("powershell", "powershell", path)
            if not exe:
                return None
            tool = "Windows PowerShell" if older else "PowerShell"
            read = partial(_powershell_errors, exe, older)
        else:
            if languages.ending_of(path.name, text) == ".bats":
                if _EXTGLOB_RE.search(text):
                    return None
                errors, cause = _new_tree_errors("bash", text, before)
                return (f"[syntax check] {cause}the tree-sitter bash parser reports {_describe_errors(errors, text)} in "
                        f"{path.name}. If this is valid code, leave it as it is.") if errors else None
            named = languages.program_of(text)
            program = {"": "bash", "bash": "bash", "sh": "sh", "dash": "sh", "ash": "sh"}.get(named)
            exe = _shell_program(path, program, ctx) if program and ctx is not None else None
            if not program or not exe:
                return None
            tool = f"{program} -n"
            read = partial(_shell_errors, program, exe)
        errors = new_errors(read(text), text, before, read)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("syntax check of %s failed: %s", path.name, e)
        return None
    if not errors:
        return None
    return f"[syntax check] {tool} reports an error in {path.name}: " + "; ".join(
        f"line {line}: {message}" for line, message in errors[:_NOTE_ERRORS])


# --------------------------------------------------------------------------- #
#  The note for non-Python files                                                #
# --------------------------------------------------------------------------- #

def other_syntax_note(path: Path, text: str,
                      ctx: Optional[LanguageContext] = None, before: Optional[str] = None) -> Optional[str]:
    """A ``[syntax check]`` note for a written non-Python source file whose
    text does not parse, or None (it parses, the text *before* had the same errors,
    the extension is not one checked, or no checker is available). Never raises; never refuses anything."""
    suffix = languages.ending_of(path.name, text)
    written = languages.of_file("x" + suffix)
    if written is not None and written.name in _SCRIPT_LANGUAGES:
        return _script_file_note(written.name, path, text, ctx if ctx is not None else active_context(), before)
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
        errors, cause = _new_tree_errors(key, text, before)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("syntax check of %s failed: %s", path.name, e)
        return None
    if not errors:
        return None
    return (f"[syntax check] {cause}the tree-sitter {_DISPLAY.get(key, key)} parser reports "
            f"{_describe_errors(errors, text)} in {path.name}. If this is valid code "
            "(a macro, or syntax newer than the parser), leave it as it is.")
