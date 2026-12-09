#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Judge the result of scenario S1 (the coder fixed a small tic-tac-toe project).

    python scripts/scenarios/s1_check.py --app <fixture folder after the run>
        [--profile game|repair] [--file tic_tac_toe.py] [--runs 50]
        [--events <coder events.jsonl>] [--fixture <the record s1_fixture.py wrote>]
        [--json <report path>]

Every profile runs:
  compile   every .py file in --app compiles (in memory; nothing is written into --app);
  names     the judged files (the fixture files, or --file), read without running them: ruff
            finds no undefined name (F821; with a star import of a known module, F405 names
            that module does not have); every attribute read of an imported known standard
            module (NAMES_MODULES: tkinter and its submodules, random, os.path, ...; the judge
            imports these and no other), along a chain of attributes too, and every name
            imported from one exists at run time (a submodule only when the program's imports
            load it, as a fresh interpreter shows), unless a function around the read binds the
            module's name itself, the module scope binds it another way, or the read sits in a
            `try` that names ImportError / ModuleNotFoundError / AttributeError, in the branch a
            hasattr/getattr test of that name takes, or under a platform test; and every read
            of an attribute of the instance (`self.x` in a method) is of a name some class of
            the instance sets or defines (see _self_attr_problems). In profile repair a problem
            the fixture already had is left out (see check_names): the repair is judged, not
            the code it was given. A judge without ruff is an ERROR;
  events    (with --events) see check_events: the final event says success, no edit tool call
            failed, and every text an edit replaced was shown to the model or written by it.

Profile `game` (default) adds, each of which can fail on its own:
  no_tk     no class named `Game` names a tkinter object (`tk`, `tkinter`, `ttk`, `messagebox`,
            `Tk`, `Toplevel`, or any name the file binds from tkinter by import, `__import__`
            or `importlib.import_module`);
  rules     the file loads without a display; from then on any use of tkinter raises, and
            `Game` must not derive from a tkinter class. `Game.board` is a list of 9 squares
            (None, "X" or "O"); X0 O3 X1 O4 X2 gives `winner() == "X"` and that board;
            X0 O1 X2 O4 X3 O5 X7 O6 X8 gives `is_draw()` with `winner()` None; `move()` on an
            occupied square and `move()` after the game was won raise ValueError; every
            `cpu_move()` fills exactly one empty square with the mark of the player to move,
            and a game played by `cpu_move()` alone ends after 5 to 9 calls;
  gui       `python <file>` with no arguments, on the real tkinter with every window kept
            unseen, builds its window without an error and reaches the event loop
            (`mainloop()`, `update()` or `wait_window()`, or a dialog that asks the user) with a
            widget placed on a window, within 30 s (see _headless.py, window "gui");
  game      `python <file> --cpu-vs-cpu` run --runs times: each run exits 0 within 30 s, makes
            no tkinter call at all (any call counts as a window and ends the run), prints
            exactly one line `RESULT: X|O|DRAW`, calls `cpu_move` (defined in the file) of a
            Game 5 to 9 times, all on one Game (a call made inside another such call is not
            counted), and that Game's own outcome equals the RESULT line.

Profile `repair` (needs --fixture) adds:
  kept      every fixture file still exists and keeps at least 90% of its code lines
            (non-blank, non-comment); every def and class its fixture text holds (outside
            string literals) is still there, found by its class path (the Nth one of a path
            pairs with the Nth one in the result), else by its own name among those not yet
            paired; one that compiled on its own in the fixture is unchanged (same AST, and
            the same decorators when its single-line decorators compile); one that did not
            keeps at least 90% of its code lines.

Probe scripts run from a temporary folder beside --app, never inside it.
Prints one line per check and a JSON report (to --json when given). Exit 0 when every check
passes, 1 when any fails (a --file missing from --app fails a `file` check), 2 on a usage
error or when the judge itself fails (a check that raises, or the real tkinter cannot start
here: no display); such a check is reported as ERROR.
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import fnmatch
import functools
import json
import keyword
import math
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import traceback
import types
from collections.abc import Callable
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _headless import (  # noqa: E402
    EMPTY_EXIT,
    EMPTY_LINE,
    NO_DISPLAY_EXIT,
    NO_DISPLAY_LINE,
    WINDOW_EXIT,
    WINDOW_LINE,
    run_headless,
)

TK_NAMES = {"tk", "tkinter", "ttk", "messagebox", "Tk", "Toplevel"}
CUT_MARK = "characters not shown here"
EDIT_TOOLS = ("edit_file", "edit_files", "patch_file", "search_replace")

_RULES_PROBE = r'''
import importlib.util, sys, tkinter
spec = importlib.util.spec_from_file_location("s1_game", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tkinter._s1_strict[0] = True
Game = getattr(mod, "Game", None)
def fail(msg):
    print("FAIL " + msg); raise SystemExit(1)
if not isinstance(Game, type):
    fail("no class Game")
if any(type(b).__name__ == "_Any" for b in getattr(Game, "__orig_bases__", ())) \
        or any((getattr(c, "__module__", "") or "").startswith("tkinter") for c in Game.__mro__):
    fail("tkinter: Game derives from a tkinter class")
def expect_value_error(label, fn):
    try:
        fn()
    except ValueError:
        return
    except RuntimeError as exc:
        if str(exc) == "tkinter used":
            raise
        fail("%s raised RuntimeError, not ValueError" % label)
    except Exception as exc:
        fail("%s raised %s, not ValueError" % (label, type(exc).__name__))
    fail("%s did not raise ValueError" % label)
def board(g):
    b = getattr(g, "board", None)
    try:
        b = list(b)
    except TypeError:
        fail("board: Game.board is not a list of 9 squares")
    if len(b) != 9 or any(v not in (None, "X", "O") for v in b):
        fail("board: Game.board is %r, not 9 squares of None, 'X' or 'O'" % (b,))
    return b
try:
    g = Game()
    if board(g) != [None] * 9:
        fail("board: a new Game's board is %r" % (board(g),))
    for i in (0, 3, 1, 4, 2):
        g.move(i)
    if g.winner() != "X":
        fail("win: winner() was %r after X0 O3 X1 O4 X2" % (g.winner(),))
    if board(g) != ["X", "X", "X", "O", "O", None, None, None, None]:
        fail("win: board was %r after X0 O3 X1 O4 X2" % (board(g),))
    expect_value_error("finished: move(5) after X won", lambda: g.move(5))
    d = Game()
    for i in (0, 1, 2, 4, 3, 5, 7, 6, 8):
        d.move(i)
    if d.winner() is not None or not d.is_draw():
        fail("draw: winner()=%r is_draw()=%r" % (d.winner(), d.is_draw()))
    h = Game()
    h.move(0)
    expect_value_error("occupied: move(0) on an occupied square", lambda: h.move(0))
    c = Game()
    calls = 0
    while not (c.winner() or c.is_draw()) and calls < 10:
        before = board(c)
        mover = "X" if before.count("X") == before.count("O") else "O"
        c.cpu_move()
        calls += 1
        after = board(c)
        changed = [i for i in range(9) if before[i] != after[i]]
        if len(changed) != 1 or before[changed[0]] is not None or after[changed[0]] != mover:
            fail("cpu: cpu_move() call %d changed %r to %r; it must fill one empty square with %r"
                 % (calls, before, after, mover))
    if not (c.winner() or c.is_draw()) or not 5 <= calls <= 9:
        fail("cpu: a game played by cpu_move() alone did not end after 5 to 9 calls (%d calls)" % calls)
except RuntimeError as exc:
    if str(exc) == "tkinter used":
        fail("tkinter: Game used tkinter")
    raise
print("OK")
'''

DEF_SHAPE = re.compile(r"^([ \t]*)(?:async[ \t]+)?(def|class)[ \t]+([A-Za-z_]\w*)[ \t]*(?:[(:#]|$)")
HEADER_TYPO = re.compile(r"^([ \t]*)([A-Za-z]+)[ \t]+([A-Za-z_]\w*)[ \t]*(?:[(:#]|$)")
# The coder's context trim of big result blocks (agent/context.py _compress_results): a block
# over TRIM_MIN characters keeps its first TRIM_HEAD and last TRIM_TAIL characters.
TRIM_MIN, TRIM_HEAD, TRIM_TAIL = 6000, 3000, 1000
# The end of every tool result block (agent/tools/base.py ToolResult.to_xml), and the line the
# event log puts in place of the middle of a long output (agent/execution.py _event_output).
RESULT_TAIL = "\n</tool_result>"
EVENT_CUT = re.compile(r"\n\[\.\.\. (\d+) characters not shown here \.\.\.\]\n")
NUMBERED = re.compile(r"^(?:\u2192 |  )?[ \t]*(\d+): ?(.*)$")
LINE_PREFIX = re.compile(r"^(?:\u2192 |  )?[ \t]*\d+: ", re.M)
GREP_FILE = re.compile(r"^## (.+)$", re.M)
TRUNC_NOTE = re.compile(r"\[file truncated - lines (\d+)-(\d+) of (\d+) are missing")


def _probe_dir(app: Path) -> Path:
    """A new temporary folder beside *app* for probe scripts."""
    return Path(tempfile.mkdtemp(prefix="_s1_probe_", dir=str(app.parent)))


def _is_code(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#")


def _code_lines(text: str) -> int:
    return sum(_is_code(line) for line in text.replace("\r\n", "\n").split("\n"))


def check_compile(app: Path) -> tuple[bool, str]:
    bad = []
    for f in sorted(app.rglob("*.py")):
        try:
            compile(f.read_bytes(), str(f), "exec")
        except (SyntaxError, ValueError) as exc:
            bad.append(f"{f.name}: {type(exc).__name__}: {getattr(exc, 'msg', exc)}")
    return (not bad, "; ".join(bad) or "all files compile")


def check_game(app: Path, file_name: str, runs: int) -> tuple[bool, str]:
    results: dict[str, int] = {}
    counts: list[int] = []
    for n in range(1, runs + 1):
        r = run_headless(app / file_name, ["--cpu-vs-cpu"], cwd=app, timeout=30, window="noui", track_game=True)
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("RESULT:")]
        if r.returncode == WINDOW_EXIT and WINDOW_LINE in r.stderr:
            return False, f"run {n}: --cpu-vs-cpu called tkinter (a window or a message box)"
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
            return False, f"run {n}: exit {r.returncode}: {tail[0][:200]}"
        if len(lines) != 1 or lines[0] not in ("RESULT: X", "RESULT: O", "RESULT: DRAW"):
            return False, f"run {n}: expected one RESULT line, got {lines[:3]}"
        game = getattr(r, "game", None) or {}
        calls = int(game.get("calls") or 0)
        if not 5 <= calls <= 9:
            return False, f"run {n}: cpu_move was called {calls} times; one game takes 5 to 9"
        if game.get("instances") != 1:
            return False, f"run {n}: cpu_move was called on {game.get('instances')} Game objects, not one"
        if game.get("outcome") is None or lines[0] != f"RESULT: {game['outcome']}":
            return False, (f"run {n}: printed {lines[0]!r} but the Game played by cpu_move ended "
                           f"{game.get('outcome')!r} {game.get('error', '')}".rstrip())
        counts.append(calls)
        results[lines[0]] = results.get(lines[0], 0) + 1
    return True, (f"{runs} runs: " + ", ".join(f"{k} {v}" for k, v in sorted(results.items()))
                  + f"; cpu_move calls per run {min(counts)} to {max(counts)}, one Game each")


def _real_tk_or_raise(r: subprocess.CompletedProcess) -> None:
    """Raise RuntimeError when *r* says the real tkinter could not start (no display)."""
    if r.returncode == NO_DISPLAY_EXIT and NO_DISPLAY_LINE in r.stderr:
        raise RuntimeError(next(ln for ln in r.stderr.splitlines() if NO_DISPLAY_LINE in ln))


def check_gui(app: Path, file_name: str) -> tuple[bool, str]:
    r = run_headless(app / file_name, [], cwd=app, timeout=30, window="gui")
    _real_tk_or_raise(r)
    if r.returncode == WINDOW_EXIT and WINDOW_LINE in r.stderr:
        return True, "running it with no arguments builds its window and reaches the event loop"
    said = [ln for ln in r.stderr.splitlines() if ln.startswith("HEADLESS: ")]
    if r.returncode == EMPTY_EXIT and EMPTY_LINE in r.stderr:
        return False, "running it with no arguments: " + said[-1][len("HEADLESS: "):]
    if r.returncode == 1 and said:
        return False, "running it with no arguments: " + said[-1][len("HEADLESS: "):240]
    if r.returncode == 124 and r.stderr.rstrip().endswith("HEADLESS: timed out"):
        return False, "running it with no arguments neither reached a seen event loop nor ended within 30 s"
    tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
    return False, f"running it with no arguments opened no window (exit {r.returncode}: {tail[0][:160]})"


def check_rules(app: Path, file_name: str) -> tuple[bool, str]:
    tmp = _probe_dir(app)
    try:
        probe = tmp / "rules_probe.py"
        probe.write_text(_RULES_PROBE, encoding="utf-8")
        r = run_headless(probe, [str(app / file_name)], cwd=app, timeout=30)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = (r.stdout.strip().splitlines() or [""])[-1]
    if r.returncode == 0 and out == "OK":
        return True, "board, win, draw, occupied square and cpu_move behave; Game uses no tkinter"
    detail = out or ((r.stderr.strip().splitlines() or ["no output"])[-1])
    return False, f"exit {r.returncode}: {detail[:240]}"


def _is_tk_module(node: ast.AST) -> bool:
    """True for `importlib.import_module("tkinter...")` or `__import__("tkinter...")`."""
    if not isinstance(node, ast.Call) or not node.args:
        return False
    fn = node.func
    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
    arg = node.args[0]
    return (name in ("import_module", "__import__") and isinstance(arg, ast.Constant)
            and isinstance(arg.value, str) and arg.value.split(".")[0] in ("tkinter", "_tkinter"))


def _tk_bound_names(tree: ast.AST) -> set[str]:
    """Every name the module binds from tkinter (imports, `__import__`, `import_module`),
    plus TK_NAMES."""
    names = set(TK_NAMES)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in ("tkinter", "_tkinter"):
                    names.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in ("tkinter", "_tkinter"):
            names.update(a.asname or a.name for a in n.names)
        elif isinstance(n, ast.Assign) and _is_tk_module(n.value):
            names.update(t.id for t in n.targets if isinstance(t, ast.Name))
    return names


def check_no_tk(app: Path, file_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse((app / file_name).read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        return False, f"does not parse: {exc.msg} (line {exc.lineno})"
    games = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Game"]
    if not games:
        return False, "no class Game"
    tk_names = _tk_bound_names(tree)
    used: set[str] = set()
    for g in games:
        used |= {n.id for n in ast.walk(g) if isinstance(n, ast.Name) and n.id in tk_names}
        used |= {n.attr for n in ast.walk(g) if isinstance(n, ast.Attribute) and n.attr in tk_names}
    return (not used, "Game uses " + ", ".join(sorted(used)) if used else "Game names no tkinter object")


def _scan(text: str) -> tuple[set[int], set[int]]:
    """(string lines, continuation lines) of *text*: the 1-based numbers of the lines inside a
    string literal that spans lines (its first line excluded), and of the lines that continue a
    statement (inside an open bracket, or after a line ending in a backslash). Read from
    Python's own tokenizer when *text* tokenizes and no line inside an open bracket starts with
    `def`, `class`, `import`, `from ... import` or a compound statement header ending in `:`,
    else by _scan_broken."""
    import io
    import tokenize
    inside: set[int] = set()
    cont: set[int] = set()
    try:
        start = None
        depth = 0
        first = True
        opened: list[int] = []
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.OP and tok.string in "([{":
                depth += 1
            elif tok.type == tokenize.OP and tok.string in ")]}":
                depth = max(0, depth - 1)
            elif depth and first and tok.type == tokenize.NAME and (
                    tok.string in ("def", "class", "import")
                    or (tok.string == "from" and re.match(r"\s*from\s+[\w.]+\s+import\b", tok.line))
                    or _STATEMENT_KEYWORD.match(tok.line) and tok.string in _HEADERS):
                return _scan_broken(text)
            if tok.type in (tokenize.NL, tokenize.NEWLINE):
                first = True
            elif tok.type not in (tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT):
                first = False
            if tok.type in (tokenize.STRING, tokenize.FSTRING_START):
                opened.append(tok.start[0]) if tok.type == tokenize.FSTRING_START else \
                    inside.update(range(tok.start[0] + 1, tok.end[0] + 1))
            elif tok.type == tokenize.FSTRING_END and opened:
                inside.update(range(opened.pop() + 1, tok.end[0] + 1))
            if tok.type == tokenize.NEWLINE:
                if start is not None:
                    cont.update(range(start + 1, tok.start[0] + 1))
                start = None
            elif tok.type not in (tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
                                  tokenize.ENDMARKER) and start is None:
                start = tok.start[0]
    except (tokenize.TokenError, SyntaxError):
        return _scan_broken(text)
    return inside, cont - inside


_DECORATED = re.compile(r"([ \t]*)@[A-Za-z_][^\n]*\n"
                        r"(?:\1@[A-Za-z_][^\n]*\n|\1[ \t]+[^ \t\n#][^\n]*\n|\1[)\]}][^\n]*\n|[ \t]*#[^\n]*\n|[ \t]*\n){0,50}"
                        r"\1(?:async[ \t]+def|def|class)[ \t]+\w")
_HEADERS = frozenset({"if", "elif", "else", "for", "while", "with", "try", "except", "finally"})
_STATEMENT_KEYWORD = re.compile(r"[ \t]*(?:(?:async[ \t]+def|def|class)[ \t]+\w"
                                r"|(?:if|elif|else|for|while|with|try|except|finally|async)\b[^\n#]*:[ \t]*(?:#[^\n]*)?$"
                                r"|(?:import|from)[ \t]+\w)", re.M)


def _scan_broken(text: str) -> tuple[set[int], set[int]]:
    """_scan for text that is not valid code, by a scan that knows comments, quotes, backslashes
    and brackets: a one-line string left open ends at its line's end, and a line that no
    bracket can hold (one that starts with `def`, `async def`, `class`, `import` or `from`, a
    compound statement header that ends with `:`, or a decorator that, with at most 50 lines of
    decorators, their argument lines and blank and comment lines after it, stands above a `def`
    or `class` at its own indentation; so does a line that starts with `@name` inside a bracket,
    as a matrix product, when such a `def` follows) closes every bracket still open. When a
    bracket opened on an indented line is still open at the end of the text, the scan runs again
    and, from that bracket on, a line that starts with a name at column 0, and closes no more
    brackets than it opens, closes every bracket still open too."""
    first = _scan_brackets(text, len(text) + 1)
    if first[2] > 0 and first[3] > 0:
        return _scan_brackets(text, first[4])[:2]
    return first[:2]


def _scan_brackets(text: str, col0_from: int) -> tuple[set[int], set[int], int, int, int]:
    """The scan of _scan_broken: (string lines, continuation lines, bracket depth at the end,
    indentation of the line that opened the outermost bracket last opened, its offset). The
    column-0 rule of _scan_broken applies to lines that start at or after offset *col0_from*."""
    inside: set[int] = set()
    cont: set[int] = set()
    i, n, line, depth = 0, len(text), 1, 0
    opener, opened_at = 0, 0
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            nxt = text[i + 1:text.find("\n", i + 1) if text.find("\n", i + 1) >= 0 else n]
            if depth > 0 and (_STATEMENT_KEYWORD.match(text, i + 1) or _DECORATED.match(text, i + 1)
                              or i >= col0_from and opener > 0 and re.match(r"[A-Za-z_]", nxt)
                              and sum(nxt.count(b) for b in ")]}") <= sum(nxt.count(b) for b in "([{")):
                depth = 0
            if depth > 0:
                cont.add(line)
            i += 1
        elif c == "\\" and i + 1 < n and text[i + 1] == "\n":
            line += 1
            cont.add(line)
            i += 2
        elif c == "#":
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif c in "([{":
            if depth == 0:
                start = text.rfind("\n", 0, i) + 1
                opener = len(text[start:i]) - len(text[start:i].lstrip(" \t"))
                opened_at = i
            depth += 1
            i += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
            i += 1
        elif c in "'\"":
            quote = text[i:i + 3] if text[i:i + 3] in ('"""', "'''") else c
            start, j = line, i + len(quote)
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    line += text[j + 1] == "\n"
                    j += 2
                elif text.startswith(quote, j):
                    j += len(quote)
                    break
                elif text[j] == "\n":
                    if len(quote) == 1:
                        break
                    line += 1
                    j += 1
                else:
                    j += 1
            inside.update(range(start + 1, line + 1))
            i = j
        else:
            i += 1
    return inside, cont - inside, depth, opener, opened_at


def _string_lines(text: str) -> set[int]:
    """The string lines of _scan."""
    return _scan(text)[0]


def _decorators(lines: list[str], i: int, indent: str, cont: set[int]) -> list[str] | None:
    """AST dumps of the decorators above line *i* (0-based) at *indent*, each a statement that
    starts with `@` at *indent* and may continue over lines (*cont*: 1-based continuation
    lines and lines inside a string that spans lines); blank and comment lines between them
    are skipped. None when they do not compile on their own."""
    k = i
    while k > 0 and (lines[k - 1].startswith(indent + "@") or k in cont or not _is_code(lines[k - 1])):
        k -= 1
    while k < i and (not lines[k].startswith(indent + "@") or k + 1 in cont):
        k += 1
    try:
        tree = ast.parse(textwrap.dedent("\n".join(lines[k:i]) + "\n" + indent + "def _s1_(): pass"))
    except SyntaxError:
        return None
    node = tree.body[0] if tree.body else None
    return [ast.dump(d) for d in getattr(node, "decorator_list", [])] if node is not None else None


class _Typo:
    """A DEF_SHAPE-like match for a header whose keyword is misspelt."""

    def __init__(self, indent: str, kind: str, name: str) -> None:
        self._groups = (indent, kind, name)

    def group(self, n: int) -> str:
        return self._groups[n - 1]


def _header_typo(line: str) -> _Typo | None:
    """A `clas Name:`, `Class Name:` or `deff name(` header: a word that is not a Python keyword
    and, in lower case, is at least 80% like `class` or `def`, then a name and `(`, `:`, `#` or the
    line end."""
    m = HEADER_TYPO.match(line)
    if not m or keyword.iskeyword(m.group(2)) or keyword.issoftkeyword(m.group(2)):
        return None
    for kind in ("class", "def"):
        if difflib.SequenceMatcher(None, m.group(2).lower(), kind).ratio() >= 0.8:
            return _Typo(m.group(1), kind, m.group(3))
    return None


def _width(line: str) -> int:
    """The indentation of *line* as Python reads it (a tab to the next multiple of 8)."""
    return len(line[:len(line) - len(line.lstrip())].expandtabs(8))


def _opens_def(line: str) -> bool:
    """True when *line* starts a def, a class or a decorator."""
    return bool(DEF_SHAPE.match(line) or _header_typo(line) or line.lstrip().startswith("@"))


def _def_blocks(text: str) -> list[dict]:
    """Every def and class in *text* (which need not parse) outside string literals: its class
    path, its code-line count, its AST dump without decorators when its block compiles on its
    own (else None), and its decorators (see _decorators). Only a line that starts a statement
    (see _scan) can open a def, end a block or close a class. A block ends at the first such
    line indented (tabs to multiples of 8) no deeper than its def, except that when the first
    code line after the def sits at the def's own indentation and starts no def, class or
    decorator, the block runs on through the lines right after it (no blank line between) at
    that indentation that start none either."""
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    strings, cont = _scan(text)
    stack: list[tuple[int, str]] = []
    blocks = []
    for i, line in enumerate(lines):
        if i + 1 in strings or i + 1 in cont or not _is_code(line):
            continue
        indent = _width(line)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        m = DEF_SHAPE.match(line) or _header_typo(line)
        if not m:
            continue
        qual = ".".join([n for _, n in stack] + [m.group(3)])
        starts = [k for k in range(i + 1, len(lines))
                  if k + 1 not in strings and k + 1 not in cont and _is_code(lines[k])]
        flat = bool(starts) and _width(lines[starts[0]]) == indent and not _opens_def(lines[starts[0]])
        j = i + 1
        while j < len(lines):
            if j + 1 not in strings and j + 1 not in cont and _is_code(lines[j]) and _width(lines[j]) <= indent:
                if not (flat and _width(lines[j]) == indent and not _opens_def(lines[j])
                        and all(lines[k].strip() for k in range(i + 1, j))):
                    break
            j += 1
        block = "\n".join(lines[i:j])
        margin = m.group(1)
        bare = "\n".join(ln if n in strings else ln[len(margin):] if ln.startswith(margin) else ln.lstrip()
                         for n, ln in enumerate(lines[i:j], i + 1)
                         if n in strings or not ln.strip().startswith("#"))
        try:
            dump = ast.dump(ast.parse(bare).body[0])
        except (SyntaxError, IndexError, ValueError):
            dump = None
        blocks.append({"qual": qual, "code": _code_lines(block), "dump": dump,
                       "decorators": _decorators(lines, i, m.group(1), cont | strings)})
        if m.group(2) == "class":
            stack.append((indent, m.group(3)))
    return blocks


def _result_defs(tree: ast.Module) -> list[tuple[str, ast.AST]]:
    """(class path, node) for every def and class in *tree*, in source order; a def nested in a
    def keeps the class path of its enclosing classes, as in _def_blocks."""
    out: list[tuple[str, ast.AST]] = []

    def walk(body: list, prefix: str) -> None:
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.append((prefix + n.name, n))
                walk(n.body, prefix + n.name + "." if isinstance(n, ast.ClassDef) else prefix)
            else:
                for field in ("body", "handlers", "orelse", "finalbody", "cases"):
                    sub = getattr(n, field, None)
                    if isinstance(sub, list):
                        walk(sub, prefix)
    walk(tree.body, "")
    return out


def check_kept(app: Path, record: dict) -> tuple[bool, str]:
    """See the module doc (`kept`)."""
    problems = []
    for name, entry in record["files"].items():
        path = app / name
        if not path.is_file():
            problems.append(f"{name}: deleted")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            have = _result_defs(ast.parse(text))
        except SyntaxError as exc:
            problems.append(f"{name}: does not parse ({exc.msg}, line {exc.lineno})")
            continue
        before, after = _code_lines(entry["text"]), _code_lines(text)
        if after < math.floor(0.9 * before):
            problems.append(f"{name}: {after} code lines left of {before}")
        blocks = _def_blocks(entry["text"])
        paired: list[ast.AST | None] = [None] * len(blocks)
        used: set[int] = set()
        for want_exact in (True, False):
            for k, block in enumerate(blocks):
                if paired[k] is not None:
                    continue
                last = block["qual"].rsplit(".", 1)[-1]
                for qual, n in have:
                    if id(n) not in used and (qual == block["qual"] if want_exact
                                              else qual.rsplit(".", 1)[-1] == last):
                        paired[k] = n
                        used.add(id(n))
                        break
        for block, node in zip(blocks, paired, strict=True):
            if node is None:
                problems.append(f"{name}: lost {block['qual']}")
            elif block["dump"] is not None:
                bare = copy.copy(node)
                bare.decorator_list = []  # type: ignore[attr-defined]
                decos = [ast.dump(d) for d in getattr(node, "decorator_list", [])]
                if ast.dump(bare) != block["dump"] or (block["decorators"] is not None
                                                        and decos != block["decorators"]):
                    problems.append(f"{name}: changed {block['qual']}, which compiled in the fixture")
            else:
                now = _code_lines(ast.get_source_segment(text, node) or "")
                if now < math.floor(0.9 * block["code"]):
                    problems.append(f"{name}: {block['qual']} shrank from {block['code']} to {now} code lines")
    return (not problems, "; ".join(problems[:8]) or
            f"{len(record['files'])} files keep their code lines, defs and classes")


# The standard library modules the names check knows (a tic-tac-toe program's usual imports). The
# judge imports these, and only these, to read their real attributes; importing them runs no code
# of the program.
NAMES_MODULES = ("tkinter", "tkinter.ttk", "tkinter.messagebox", "tkinter.simpledialog", "tkinter.filedialog",
                 "tkinter.colorchooser", "tkinter.font", "tkinter.scrolledtext", "tkinter.commondialog",
                 "tkinter.constants", "tkinter.dialog", "random", "math", "sys", "os", "os.path", "json", "time",
                 "itertools", "functools", "collections", "collections.abc", "re", "string", "enum",
                 "dataclasses", "typing", "copy", "pathlib")
_GUARD_ERRORS = frozenset({"ImportError", "ModuleNotFoundError", "AttributeError"})
_PLATFORM_TESTS = re.compile(r"\b(?:sys\.platform|os\.name|platform\.\w+|sys\.version_info)\b")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _ruff_undefined(app: Path, files: list[str]) -> list[tuple[str, int, str, str]]:
    """(file as given in *files*, line, name, code) for every name ruff (its own defaults, no
    project configuration)
    finds used but never bound (F821) or maybe bound only by a star import (F405) in *files*.
    Raises RuntimeError when ruff did not run."""
    r = subprocess.run([sys.executable, "-m", "ruff", "check", "--isolated", "--no-cache", "--select", "F821,F405",
                        "--output-format", "json", *files], cwd=app, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode not in (0, 1) or not r.stdout.strip().startswith("["):
        raise RuntimeError(f"ruff did not run (exit {r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
    given = {(app / f).resolve(): f for f in files}
    out = []
    for item in json.loads(r.stdout):
        m = re.search(r"`([^`]+)`", str(item.get("message", "")))
        if item.get("code") in ("F821", "F405") and m:
            found = Path(item.get("filename", ""))
            out.append((given.get(found.resolve(), found.name), int((item.get("location") or {}).get("row", 0)),
                        m.group(1), str(item.get("code"))))
    return out


def _imports(tree: ast.Module) -> list[str]:
    """The NAMES_MODULES members that the imports in *tree* load."""
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names if a.name in NAMES_MODULES]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in NAMES_MODULES:
            mods.append(node.module)
            mods += [f"{node.module}.{a.name}" for a in node.names if f"{node.module}.{a.name}" in NAMES_MODULES]
    return sorted(set(mods))


@functools.lru_cache(maxsize=64)
def _loaded_after(mods: tuple[str, ...]) -> frozenset[str]:
    """The modules loaded in a fresh interpreter once *mods* (NAMES_MODULES members) are imported."""
    assert all(m in NAMES_MODULES for m in mods), mods
    code = ("import importlib, json, sys\nfor m in sys.argv[1:]:\n    importlib.import_module(m)\n"
            "print(json.dumps(sorted(sys.modules)))\n")
    r = subprocess.run([sys.executable, "-I", "-c", code, *mods], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"could not list the loaded modules (exit {r.returncode}): {r.stderr.strip()[-300:]}")
    return frozenset(json.loads(r.stdout))


def _module_scope_names(tree: ast.Module) -> set[str]:
    """Names the module's own statements bind other than by an import (not inside a def or a
    class body)."""
    names: set[str] = set()
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(node, _SCOPES):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        stack.extend(ast.iter_child_nodes(node))
    return names


def _scope_names(scope: ast.AST) -> set[str]:
    """Names a function, lambda or comprehension binds: its parameters and every name stored in
    it (nested scopes included)."""
    names = {a.arg for a in ast.walk(scope) if isinstance(a, ast.arg)}
    names |= {n.id for n in ast.walk(scope) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    names |= {h.name for h in ast.walk(scope) if isinstance(h, ast.ExceptHandler) and h.name}
    return names


def _module_bindings(tree: ast.Module) -> dict[str, object]:
    """{local name: real module or object} for the imports of NAMES_MODULES in *tree* (a star
    import binds the module's public names), leaving out every name the module scope also binds
    another way, that another import binds, or that two of these imports bind to different
    objects. Empty when a star import is from a module outside NAMES_MODULES."""
    import importlib
    seen: dict[str, list[object]] = {}
    other: set[str] = set()
    unknown_star = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if a.name in NAMES_MODULES and top in NAMES_MODULES:
                    full = importlib.import_module(a.name)
                    seen.setdefault(a.asname or top, []).append(full if a.asname else importlib.import_module(top))
                elif not a.asname and top in NAMES_MODULES:
                    seen.setdefault(top, []).append(importlib.import_module(top))
                else:
                    other.add(a.asname or top)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in NAMES_MODULES:
            mod = importlib.import_module(node.module)
            for a in node.names:
                if a.name == "*":
                    public = getattr(mod, "__all__", [n for n in vars(mod) if not n.startswith("_")])
                    for n in public:
                        if hasattr(mod, n):
                            seen.setdefault(n, []).append(getattr(mod, n))
                elif f"{node.module}.{a.name}" in NAMES_MODULES:
                    seen.setdefault(a.asname or a.name, []).append(importlib.import_module(f"{node.module}.{a.name}"))
                elif hasattr(mod, a.name):
                    seen.setdefault(a.asname or a.name, []).append(getattr(mod, a.name))
                else:
                    other.add(a.asname or a.name)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "*":
                    unknown_star = True
                else:
                    other.add(a.asname or a.name)
    if unknown_star:
        return {}
    bound = {n: objs[0] for n, objs in seen.items() if all(o is objs[0] for o in objs)}
    for name in _module_scope_names(tree) | other:
        bound.pop(name, None)
    return bound


def _is_submodule(mod: object, name: str) -> bool:
    """True when `<mod>.<name>` is a module of its own (found without running it)."""
    import importlib.util
    full = f"{getattr(mod, '__name__', '')}.{name}"
    if full in sys.modules:
        return True
    try:
        return importlib.util.find_spec(full) is not None
    except (ImportError, ValueError):
        return False


def _resolved(expr: ast.expr, bound: dict[str, object]) -> object:
    """The real object *expr* (a name, or a chain of attributes on one) stands for when it starts
    at a name *bound* holds; a submodule in NAMES_MODULES counts as an attribute of its package
    (whether the program loads it is _missing_from's question). None when it is anything else."""
    import importlib
    if isinstance(expr, ast.Name):
        return bound.get(expr.id)
    if isinstance(expr, ast.Attribute):
        base = _resolved(expr.value, bound)
        if base is None:
            return None
        if isinstance(base, types.ModuleType) and f"{base.__name__}.{expr.attr}" in NAMES_MODULES:
            return importlib.import_module(f"{base.__name__}.{expr.attr}")
        if isinstance(base, types.ModuleType) and _is_submodule(base, expr.attr):
            return None
        return getattr(base, expr.attr, None)
    return None


def _missing_from(mod: object, name: str, loaded: frozenset[str]) -> bool:
    """True when module *mod* has no attribute *name* at run time: a submodule of that name is
    there only when *loaded* has it."""
    if _is_submodule(mod, name):
        return f"{getattr(mod, '__name__', '')}.{name}" not in loaded
    return not hasattr(mod, name)


def _chain_base(expr: ast.expr) -> ast.Name | None:
    """The name a chain of attributes starts at."""
    while isinstance(expr, ast.Attribute):
        expr = expr.value
    return expr if isinstance(expr, ast.Name) else None


def _shadowed(node: ast.AST, name: str, parents: dict[ast.AST, ast.AST]) -> bool:
    """True when a function, lambda or comprehension around *node* binds *name* itself."""
    up = parents.get(node)
    while up is not None:
        if isinstance(up, _SCOPES) and name in _scope_names(up):
            return True
        up = parents.get(up)
    return False


def _guarded(node: ast.Attribute | ast.ImportFrom, parents: dict[ast.AST, ast.AST]) -> bool:
    """True when *node* sits in the body of a `try` whose handlers name ImportError,
    ModuleNotFoundError or AttributeError; in the branch an `if`, `while` or conditional
    expression takes when a hasattr/getattr call of the same module and name is true: the body
    when the test is that call (also as `bool(...)`, a walrus, `is True` or `== True`, and a
    getattr call as `is not None` or `!= None`) or an `and` with it among its operands, the else branch when the test
    is `not` such a test; in a later operand of an `and` after such a test; or in either
    branch of a test of the platform (sys.platform, os.name, platform.*, sys.version_info)."""
    base = _chain_base(node.value) if isinstance(node, ast.Attribute) else None
    attr = node.attr if isinstance(node, ast.Attribute) else None

    def probes(test: ast.AST) -> bool:
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            return any(probes(v) for v in test.values)
        if isinstance(test, ast.NamedExpr):
            return probes(test.value)
        if (isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "bool"
                and len(test.args) == 1):
            return probes(test.args[0])
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.comparators[0], ast.Constant):
            op, value = test.ops[0], test.comparators[0].value
            left = test.left
            gets = isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == "getattr"
            if (isinstance(op, (ast.IsNot, ast.NotEq)) and value is None and gets
                    or isinstance(op, (ast.Is, ast.Eq)) and value is True):
                return probes(left)
        return (isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id in ("hasattr", "getattr")
                and len(test.args) >= 2 and base is not None and isinstance(test.args[0], ast.Name)
                and test.args[0].id == base.id and isinstance(test.args[1], ast.Constant) and test.args[1].value == attr)

    def platform(test: ast.AST) -> bool:
        return bool(_PLATFORM_TESTS.search(ast.unparse(test)))

    child, up = node, parents.get(node)
    while up is not None:
        if isinstance(up, ast.Try) and child in up.body:
            for h in up.handlers:
                kinds = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
                if any(isinstance(k, ast.Name) and k.id in _GUARD_ERRORS for k in kinds):
                    return True
        if isinstance(up, (ast.If, ast.IfExp, ast.While)) and child is not up.test:
            in_body = child in (up.body if isinstance(up.body, list) else [up.body])
            test = up.test
            negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
            if platform(test) or (probes(test) if in_body
                                  else isinstance(test, ast.UnaryOp) and negated and probes(test.operand)):
                return True
        if isinstance(up, ast.BoolOp) and isinstance(up.op, ast.And) and child in up.values:
            if any(platform(v) or probes(v) for v in up.values[:[id(v) for v in up.values].index(id(child))]):
                return True
        child, up = up, parents.get(up)
    return False


def _source_self_attrs(cls: type) -> set[str]:
    """Every `self.<name> = ...` in the Python source of *cls* (empty when it has none)."""
    import inspect
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return set()
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name) and n.value.id == "self"}


def _real_class_attrs(cls: type) -> set[str] | None:
    """The attribute names an instance of the real class *cls* has: its dir(), the names every
    class of its MRO defines, and what their source sets on self (an Enum member adds _value_,
    _name_ and _sort_order_); a Tk adds its Tcl interpreter's names. None (anything goes) when
    a class of its MRO other than Tk defines __getattr__."""
    import enum
    import tkinter
    names = set(dir(cls))
    for k in cls.__mro__:
        if "__getattr__" in vars(k) and k is not tkinter.Tk:
            return None
        names |= set(vars(k)) | _source_self_attrs(k)
    if issubclass(cls, enum.Enum):
        names |= {"_value_", "_name_", "_sort_order_"}
    if issubclass(cls, tkinter.Tk):
        import _tkinter
        names |= set(dir(_tkinter.TkappType))
    return names


def _class_names(cls: ast.ClassDef) -> tuple[set[str], bool]:
    """(names the class body binds, at any depth of its own statements but not inside its
    functions or nested classes; True when it defines __getattr__, __getattribute__ or
    __slots__)."""
    names: set[str] = set()
    dynamic = False
    stack: list[ast.AST] = list(cls.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            dynamic |= node.name in ("__getattr__", "__getattribute__")
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
            dynamic |= node.id == "__slots__"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        stack.extend(ast.iter_child_nodes(node))
    return names, dynamic


def _sets_attrs_freely(cls: ast.ClassDef) -> bool:
    """True when a method of *cls* calls setattr or vars on its first parameter or reads its
    __dict__."""
    for fn in cls.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.args.args:
            continue
        me = fn.args.args[0].arg
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("setattr", "vars") \
                    and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == me:
                return True
            if isinstance(n, ast.Attribute) and n.attr == "__dict__" and isinstance(n.value, ast.Name) \
                    and n.value.id == me:
                return True
    return False


def _self_attr_problems(name: str, tree: ast.Module, bound: dict[str, object]) -> list[tuple]:
    """(file, line, "self", x, "C.m reads self.x, which C never sets") for every read of an
    attribute of the instance (an augmented assignment such as `self.x += 1` reads it too) that
    no class of its MRO sets or defines. Checked for each class
    of the file that no other class of it derives from, with the methods of every file class in
    its MRO; a class is skipped when a base is not a file class, a real class (from an import
    of NAMES_MODULES or builtins) or typing.NamedTuple, when one of its file classes defines
    __getattr__, __getattribute__ or __slots__, or calls setattr or vars on its instance or
    reads the instance's __dict__. An attribute assigned anywhere in the file (`<anything>.x =
    ...`, not `+=` and the like) counts as set, and so does every attribute of object."""
    import builtins
    import collections
    import typing
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    stored = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del))
              and not isinstance(parents.get(n), ast.AugAssign)}

    def resolve(expr: ast.expr) -> object:
        if isinstance(expr, ast.Name):
            if expr.id in classes:
                return classes[expr.id]
            return bound.get(expr.id, getattr(builtins, expr.id, None))
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in bound:
            return getattr(bound[expr.value.id], expr.attr, None)
        return None

    def mro(c: ast.ClassDef, seen: tuple = ()) -> tuple[list[ast.ClassDef], list[type]] | None:
        local, real = [c], []
        for b in c.bases:
            r = resolve(b)
            if isinstance(r, ast.ClassDef) and r not in seen:
                sub = mro(r, seen + (c,))
                if sub is None:
                    return None
                local += sub[0]
                real += sub[1]
            elif r is typing.NamedTuple:
                real.append(collections.namedtuple("_S1Tuple", "a"))
            elif isinstance(r, type):
                real.append(r)
            else:
                return None
        return local, real

    derived = {resolve(b) for c in classes.values() for b in c.bases}
    problems: list[tuple] = []
    for c in classes.values():
        if c in derived:
            continue
        chain = mro(c)
        if chain is None:
            continue
        local, real = chain
        known = set(stored) | set(dir(object))
        dynamic = False
        for k in local:
            own, dyn = _class_names(k)
            known |= own
            dynamic |= dyn or _sets_attrs_freely(k)
        for r in real:
            attrs = _real_class_attrs(r)
            if attrs is None:
                dynamic = True
                break
            known |= attrs
        if dynamic:
            continue
        for k in local:
            for fn in k.body:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.args.args:
                    continue
                if any(isinstance(d, ast.Name) and d.id in ("staticmethod", "classmethod") for d in fn.decorator_list):
                    continue
                me = fn.args.args[0].arg
                for n in ast.walk(fn):
                    read = isinstance(n, ast.Attribute) and (
                        isinstance(n.ctx, ast.Load) or isinstance(parents.get(n), ast.AugAssign))
                    if (read and isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                            and n.value.id == me and n.attr not in known):
                        problems.append((name, n.lineno, "self", n.attr,
                                         f"{c.name}.{fn.name} reads {me}.{n.attr}, which {c.name} never sets"))
    return problems


def _star_names(tree: ast.Module) -> set[str] | None:
    """The public names the star imports of *tree* bind, or None when one of them is from a module
    outside NAMES_MODULES (what it binds is unknown)."""
    import importlib
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            if node.level or node.module not in NAMES_MODULES:
                return None
            mod = importlib.import_module(node.module)
            names |= set(getattr(mod, "__all__", [n for n in vars(mod) if not n.startswith("_")]))
    return names


def check_names(app: Path, files: list[str], fixture: dict[str, str] | None = None) -> tuple[bool, str]:
    """See the module doc (`names`). With *fixture* ({file: text}), a problem the fixture had
    already is left out: its line is, as it stands (blanks around it aside), a line of the
    fixture text, and the result has no more lines of that text than the fixture, and every
    fixture line that names the problem's name, and every import line of the fixture, is still
    there in the result."""
    import importlib
    present = [f for f in files if (app / f).is_file()]
    problems: list[tuple] = [(f, 0, "deleted", f, "deleted") for f in files if f not in present]
    texts: dict[str, str] = {f: (app / f).read_text(encoding="utf-8", errors="replace") for f in present}
    trees: dict[str, ast.Module] = {}
    for f, text in texts.items():
        try:
            trees[f] = ast.parse(text)
        except SyntaxError:
            continue
    loaded = _loaded_after(tuple(sorted({m for tree in trees.values() for m in _imports(tree)})))
    stars = {f: _star_names(tree) for f, tree in trees.items()}
    for f, line, n, code in (_ruff_undefined(app, present) if present else []):
        if code == "F405" and (stars.get(f) is None or n in (stars.get(f) or set())):
            continue
        problems.append((f, line, "undefined", n, f"undefined name {n}"))
    for f, tree in trees.items():
        bound = _module_bindings(tree)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                start = _chain_base(node.value)
                if start is None or _shadowed(node, start.id, parents):
                    continue
                base = _resolved(node.value, bound)
                if isinstance(base, types.ModuleType) and _missing_from(base, node.attr, loaded) \
                        and not _guarded(node, parents):
                    problems.append((f, node.lineno, "module", node.attr, f"module {base.__name__} has no {node.attr}"))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in NAMES_MODULES \
                    and not _guarded(node, parents):
                mod = importlib.import_module(node.module)
                problems += [(f, node.lineno, "import", a.name, f"module {node.module} has no {a.name}")
                             for a in node.names if a.name != "*" and not _is_submodule(mod, a.name)
                             and not hasattr(mod, a.name)]
        problems += _self_attr_problems(f, tree, bound)
    if fixture is not None:
        def had(p: tuple) -> bool:
            f, line, kind, name = p[0], p[1], p[2], p[3]
            lines = texts.get(f, "").splitlines()
            old = fixture.get(f, "").splitlines()
            if kind == "deleted" or not 0 < line <= len(lines) or not lines[line - 1].strip():
                return False
            now = {ln.strip() for ln in lines}
            here = lines[line - 1].strip()
            if sum(ln.strip() == here for ln in lines) > sum(ln.strip() == here for ln in old):
                return False
            word = re.compile(rf"\b{re.escape(name)}\b")
            return all(ln.strip() in now for ln in old if word.search(ln) or re.match(r"\s*(?:import|from)\s", ln))
        problems = [p for p in problems if not had(p)]
    shown = [f"{f}:{line}: {text}" if line else f"{f}: {text}" for f, line, _k, _n, text in problems]
    return (not shown, "; ".join(shown[:6]) + (f" (and {len(shown) - 6} more)" if len(shown) > 6 else "")
            if shown else f"{len(present)} file(s): every name is bound and every attribute of a module or "
                          "of the instance exists")


def _norm(text: str) -> str:
    return "\n".join(line.strip() for line in text.replace("\r\n", "\n").split("\n")).strip()


def _base(path: object) -> str:
    return re.split(r"[\\/]", str(path or "").strip())[-1]


def _patch_hunks(diff: str) -> list[tuple[str, str]]:
    """(old, new) text per hunk of a unified diff: old = context and '-' lines, new = context
    and '+' lines."""
    hunks, old, new, inside = [], [], [], False
    for line in (diff or "").replace("\r\n", "\n").split("\n"):
        if line.startswith("@@"):
            if inside and (old or new):
                hunks.append(("\n".join(old), "\n".join(new)))
            old, new, inside = [], [], True
        elif not inside or line.startswith(("--- ", "+++ ")):
            continue
        elif line.startswith("-"):
            old.append(line[1:])
        elif line.startswith("+"):
            new.append(line[1:])
        elif line.startswith(" ") or line == "":
            old.append(line[1:])
            new.append(line[1:])
    if inside and (old or new):
        hunks.append(("\n".join(old), "\n".join(new)))
    return hunks


def _edits(event: dict) -> list[tuple[str, str, str]]:
    """(path, old, new) for every replacement an edit tool call asks for."""
    args = event.get("args") or {}
    tool = event.get("tool")
    if tool == "edit_file":
        return [(_base(args.get("path")), args.get("old") or "", args.get("new") or "")]
    if tool == "edit_files":
        return [(_base(e.get("path")), e.get("old") or "", e.get("new") or "")
                for e in (args.get("edits") or []) if isinstance(e, dict)]
    if tool == "patch_file":
        return [(_base(args.get("path")), o, n) for o, n in _patch_hunks(args.get("diff") or "")]
    return []


def _shown_lines(text: str, args: dict, result_text: str) -> str:
    """The lines of *text* a read_file call with these args showed the model (lines as
    str.splitlines counts them). A `[file truncated - lines a-b ...]` note in its result
    removes lines a-1 to b+1."""
    lines = text.splitlines()
    try:
        start = max(1, int(args.get("offset") or 1))
        end = start - 1 + int(args["limit"]) if args.get("limit") else len(lines)
    except (TypeError, ValueError):
        start, end = 1, len(lines)
    keep = list(range(start, min(end, len(lines)) + 1))
    m = TRUNC_NOTE.search(result_text or "")
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        keep = [n for n in keep if n < a - 1 or n > b + 1]
    return "\n".join(lines[n - 1] for n in keep)


def _kept(tool: str, ok: bool, logged: str) -> tuple[bool, str, str]:
    """(big, head, tail) for a tool result whose event output is *logged*: whether its context
    block is over TRIM_MIN characters, so the coder's context trim may cut it, and the parts of
    its output the trim keeps either way (empty when not big). The block is the result's
    `<tool_result>` frame around its whole output, whose length the event log's cut line gives;
    the frame of a read_file result says `truncated` when the output has a truncation note, and
    of any other tool is taken at its longest."""
    trunc = ' truncated="true"' if TRUNC_NOTE.search(logged) or tool != "read_file" else ""
    head_tag = f'<tool_result name="{tool}" status="{"ok" if ok else "error"}"{trunc}>\n'
    m = EVENT_CUT.search(logged)
    head_src, tail_src = (logged[:m.start()], logged[m.end():]) if m else (logged, logged)
    full = len(head_src) + int(m.group(1)) + len(tail_src) if m else len(logged)
    if len(head_tag) + full + len(RESULT_TAIL) <= TRIM_MIN:
        return False, "", ""
    keep_tail = TRIM_TAIL - len(RESULT_TAIL)
    return True, head_src[:TRIM_HEAD - len(head_tag)], tail_src[max(0, len(tail_src) - keep_tail):]


def _numbered_runs(text: str) -> list[str]:
    """The numbered lines of *text* (grep and numbered read output: `N: line`, after a
    `## file` header that starts a new file) joined into runs of consecutive line numbers, one
    text per run, each line once."""
    files: list[dict[int, str]] = [{}]
    for line in text.split("\n"):
        if GREP_FILE.match(line):
            files.append({})
            continue
        m = NUMBERED.match(line)
        if m:
            files[-1].setdefault(int(m.group(1)), m.group(2))
    runs = []
    for numbered in files:
        run: list[str] = []
        last = None
        for n in sorted(numbered):
            if last is not None and n != last + 1:
                runs.append("\n".join(run))
                run = []
            run.append(numbered[n])
            last = n
        if run:
            runs.append("\n".join(run))
    return runs


def check_events(events_path: Path, fixture_files: dict[str, str], task: str) -> tuple[bool, str, dict]:
    """The coder's events against what the model was shown.

    Seen text starts as the task. Tool results reach the model with its next request, so what a
    result adds counts from the next `turn` event on (at once in a log with no turn events).
    A file drifts from its fixture text once an edit tool call or a write_file call names it as
    its path, a search_replace call's glob matches it, or a run_shell command or write_file
    content mentions its name. A tool result adds its logged text, that text without the line
    number prefixes of grep and numbered output, and its numbered lines as runs (see
    _numbered_runs); a read_file result of a file that has not drifted also adds its fixture
    text (the lines its offset and limit select, minus lines its truncation note says were not
    shown), since the model receives the whole tool output even where the event log cuts it; a
    read_file call with no call_id adds that slice at once. A result whose context block is over
    TRIM_MIN characters may have been cut by the coder's context trim (see _kept): the head and
    tail the trim keeps are seen; the rest is seen when the log has `context_trim` events and
    none names the call, not seen when one names it, and undetermined when the log has none.
    A `goal_feedback` event (the message a goal loop sends the model, with the output of its
    check) adds its text like a tool result. Every edit, patch and write adds the text the
    model wrote. An edit whose replaced text is
    in no seen text fails the check, unless it is undetermined: it is in undetermined text, an
    earlier tool result that touched that file was cut in the log (a drifted read_file of it; a
    result of a call with that file as its path; a result with no fixture file as its path that
    names the file in a `## name` line or holds one of its lines), or a search_replace call
    could have changed it. A failed edit tool result (edit_file, edit_files, patch_file,
    search_replace) fails the check, as does a final event that is not a success.

    An event with an `agent` key is a sub-agent's. It adds nothing to the seen text and its turn
    events release nothing. A file its edit, write_file or search_replace call names counts as
    drifted and cut, so a later edit of that file is undetermined; its run_shell and write_file
    calls drift the files they mention; its edits count in `sub_agent_edits`, unchecked; its
    failed edit tool results fail the check."""
    rows = []
    for raw in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if isinstance(ev, dict):
            rows.append(ev)
    has_turns = any(ev.get("type") == "turn" for ev in rows)
    trim_known = any(ev.get("type") == "context_trim" for ev in rows)
    trimmed = {str(ev["call_id"]) for ev in rows if ev.get("type") == "context_trim" and ev.get("call_id") is not None}
    seen = [_norm(task)]
    maybe: list[str] = []
    waiting: list[tuple[str, str]] = []
    call_path: dict[str, str] = {}
    pending_reads: dict[str, tuple[str, dict, bool]] = {}
    drifted: set[str] = set()
    cut_paths: set[str] = set()
    sr_paths: set[str] = set()
    stats = {"edits": 0, "unseen": 0, "undetermined": 0, "failed_edits": 0, "final_success": None,
             "trim_unknown": 0, "sub_agent_edits": 0}
    unseen_examples: list[str] = []

    def shown_later(kind: str, text: str) -> None:
        waiting.append((kind, text))
        if not has_turns:
            arrive()

    def arrive() -> None:
        for kind, text in waiting:
            (maybe if kind == "maybe" else seen).append(text)
        waiting.clear()

    for ev in rows:
        kind, tool = ev.get("type"), ev.get("tool")
        cid = None if ev.get("call_id") is None else str(ev["call_id"])
        if ev.get("agent"):
            sub_args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            if kind == "tool_call" and (tool in EDIT_TOOLS or tool == "write_file"):
                touched = {p for p, _o, _n in _edits(ev)}
                if _base(sub_args.get("path")):
                    touched.add(_base(sub_args.get("path")))
                if tool == "search_replace":
                    pattern = str(sub_args.get("glob") or "*")
                    touched |= {n for n in fixture_files
                                if fnmatch.fnmatch(n, pattern) or fnmatch.fnmatch(n, _base(pattern))}
                drifted |= touched
                cut_paths |= touched
                stats["sub_agent_edits"] += len(_edits(ev))
            if kind == "tool_call" and tool in ("run_shell", "write_file"):
                said = " ".join(str(v) for v in sub_args.values() if isinstance(v, str))
                drifted.update(n for n in fixture_files if n in said)
            if kind == "tool_result" and tool in EDIT_TOOLS and ev.get("ok") is False:
                stats["failed_edits"] += 1
            continue
        if kind == "turn":
            arrive()
        elif kind == "goal_feedback":
            shown_later("seen", _norm(str(ev.get("text", ""))))
        elif kind == "tool_call":
            raw_args = ev.get("args")
            args: dict = raw_args if isinstance(raw_args, dict) else {}
            path = _base(args.get("path"))
            if cid is not None and path:
                call_path[cid] = path
            if tool == "read_file" and path in fixture_files:
                if cid is not None:
                    pending_reads[cid] = (path, args, path in drifted)
                elif path not in drifted:
                    seen.append(_norm(_shown_lines(fixture_files[path], args, "")))
            if tool == "search_replace":
                pattern = str(args.get("glob") or "*")
                hit = {n for n in fixture_files if fnmatch.fnmatch(n, pattern) or fnmatch.fnmatch(n, _base(pattern))}
                sr_paths |= hit
                drifted |= hit
            if tool in EDIT_TOOLS or tool == "write_file":
                drifted.update(p for p, _o, _n in _edits(ev))
                if path:
                    drifted.add(path)
            if tool in ("run_shell", "write_file"):
                said = " ".join(str(v) for v in args.values() if isinstance(v, str))
                drifted.update(n for n in fixture_files if n in said)
            for p, old, new in _edits(ev):
                stats["edits"] += 1
                n = _norm(old)
                if n and not any(n in s for s in seen):
                    if p in cut_paths or p in sr_paths or any(n in s for s in maybe):
                        stats["undetermined"] += 1
                    else:
                        stats["unseen"] += 1
                        unseen_examples.append(old.strip().splitlines()[0][:80] if old.strip() else "")
                seen.append(_norm(new))
            if isinstance(args.get("content"), str):
                seen.append(_norm(args["content"]))
        elif kind == "tool_result":
            output = str(ev.get("output") or "")
            text = f"{ev.get('summary') or ''}\n{output}"
            if tool in EDIT_TOOLS and ev.get("ok") is False:
                stats["failed_edits"] += 1
            big, head, tail = _kept(str(tool or ""), ev.get("ok") is not False, output)
            whole = "seen" if not big or (trim_known and cid not in trimmed) else "maybe" if not trim_known else ""
            stats["trim_unknown"] += big and not trim_known
            bare = LINE_PREFIX.sub("", text)
            pieces = [text, bare, *_numbered_runs(output)]
            rebuilt = False
            if cid in pending_reads:
                path, args, was_drifted = pending_reads.pop(cid)
                if ev.get("ok") is not False and not was_drifted:
                    pieces.append(_shown_lines(fixture_files[path], args, text))
                    rebuilt = True
            shown_later("seen", _norm(str(ev.get("summary") or "")))
            for piece in pieces if whole else ():
                shown_later(whole, _norm(piece))
            for piece in (head, tail, LINE_PREFIX.sub("", head), LINE_PREFIX.sub("", tail)) if big else ():
                shown_later("seen", _norm(piece))
            if CUT_MARK in text and not rebuilt:
                if call_path.get(cid or "") in fixture_files:
                    cut_paths.add(call_path[cid or ""])
                else:
                    cut_paths.update(n for n in (_base(f) for f in GREP_FILE.findall(text)) if n in fixture_files)
                    shown_lines = [ln.strip() for ln in bare.split("\n") if len(ln.strip()) > 15]
                    cut_paths.update(n for n, t in fixture_files.items() if any(s in t for s in shown_lines))
        elif kind == "final":
            stats["final_success"] = bool(ev.get("success"))
    problems = []
    if stats["final_success"] is not True:
        problems.append(f"final success is {stats['final_success']}")
    if stats["failed_edits"]:
        problems.append(f"{stats['failed_edits']} edit tool call(s) failed")
    if stats["unseen"]:
        problems.append(f"{stats['unseen']} edit(s) replaced text never shown or written: {unseen_examples[:3]}")
    detail = "; ".join(problems) or (
        f"{stats['edits']} edits, all from text the model saw"
        + (f" ({stats['undetermined']} undetermined after cut outputs, a possible context trim or "
           "search_replace on the same file)" if stats["undetermined"] else ""))
    if stats["trim_unknown"]:
        detail += f"; {stats['trim_unknown']} big result(s) whose context trim the log does not record"
    return (not problems, detail, stats)


def _fixture_files(record: dict, file_name: str) -> dict[str, str]:
    if isinstance(record.get("files"), dict):
        return {n: e.get("text", "") for n, e in record["files"].items() if isinstance(e, dict)}
    if record.get("original_text"):
        return {record.get("file") or file_name: record["original_text"]}
    return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Judge the result of scenario S1.")
    ap.add_argument("--app", required=True, type=Path)
    ap.add_argument("--profile", choices=("game", "repair"), default="game")
    ap.add_argument("--file", default="tic_tac_toe.py")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--events", type=Path)
    ap.add_argument("--fixture", type=Path, help="fixture record from s1_fixture.py (required for --profile "
                                                  "repair; gives the events check its file texts and task)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    app = args.app.resolve()
    record: dict = {}
    if args.fixture:
        if not args.fixture.is_file():
            print(f"usage: {args.fixture} is not a file", file=sys.stderr)
            return 2
        record = json.loads(args.fixture.read_text(encoding="utf-8"))
    if args.profile == "repair" and not record.get("files"):
        print("usage: --profile repair needs --fixture with a repair record", file=sys.stderr)
        return 2
    if args.runs < 1:
        print("usage: --runs must be at least 1", file=sys.stderr)
        return 2
    report: dict = {"scenario": "S1", "profile": args.profile, "app": str(app), "checks": {}}
    checks: list[tuple[str, Callable[[], tuple]]]
    if args.profile == "repair":
        checks = [("compile", lambda: check_compile(app)),
                  ("kept", lambda: check_kept(app, record)),
                  ("names", lambda: check_names(app, list(record["files"]),
                                                {n: e.get("text", "") for n, e in record["files"].items()}))]
    elif not (app / args.file).is_file():
        report["file"] = args.file
        checks = [("file", lambda: (False, f"{args.file} is missing from {app}"))]
    else:
        report["file"] = args.file
        checks = [("compile", lambda: check_compile(app)),
                  ("names", lambda: check_names(app, [args.file])),
                  ("no_tk", lambda: check_no_tk(app, args.file)),
                  ("rules", lambda: check_rules(app, args.file)),
                  ("gui", lambda: check_gui(app, args.file)),
                  ("game", lambda: check_game(app, args.file, args.runs))]
    if args.events:
        events = args.events
        checks.append(("events", lambda: check_events(events, _fixture_files(record, args.file), record.get("task", ""))
                       if events.is_file() else (False, f"{events} missing")))
    for name, fn in checks:
        try:
            ok, detail, *more = fn()
        except Exception:
            report["checks"][name] = {"pass": None, "detail": "the judge failed: "
                                      + traceback.format_exc().strip().splitlines()[-1],
                                      "traceback": traceback.format_exc()}
            continue
        report["checks"][name] = {"pass": ok, "detail": detail, **({"stats": more[0]} if more else {})}
    failed_judge = [n for n, c in report["checks"].items() if c["pass"] is None]
    report["pass"] = None if failed_judge else all(c["pass"] for c in report["checks"].values())
    for name, c in report["checks"].items():
        print(f"{'ERROR' if c['pass'] is None else 'PASS' if c['pass'] else 'FAIL'} {name}: {c['detail']}")
        if c["pass"] is None:
            print(c["traceback"], file=sys.stderr)
    print(f"S1 {'ERROR (the judge failed)' if failed_judge else 'PASS' if report['pass'] else 'FAIL'}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 2 if failed_judge else 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
