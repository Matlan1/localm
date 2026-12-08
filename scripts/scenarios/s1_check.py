#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Judge the result of scenario S1 (the coder fixed a small tic-tac-toe project).

    python scripts/scenarios/s1_check.py --app <fixture folder after the run>
        [--profile game|repair] [--file tic_tac_toe.py] [--runs 50]
        [--events <coder events.jsonl>] [--fixture <the record s1_fixture.py wrote>]
        [--json <report path>]

Every profile runs:
  compile   every .py file in --app compiles (in memory; nothing is written into --app);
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
            keeps at least 90% of its code lines;
  probe     each fixture file imports on the real tkinter with every window kept unseen
            (_headless.py, window "probe"); every class it defines that no other class of it
            derives from, and whose constructor needs at most one argument, is built (a
            parameter named like a master widget gets a hidden root window, any other needed
            one a stand-in that accepts everything); every public method it has from the
            file's classes runs (no-argument methods once, one-argument methods with 0 to 8,
            and once with an event when each of those failed on its argument; each call given
            5 s). A NameError, or an AttributeError that is not about an argument the probe
            passed, fails it; a call whose AttributeError is about the instance itself runs
            again after every other method, and fails it only if it fails again.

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

_REPAIR_PROBE = r'''
import importlib.util, inspect, json, sys, time, tkinter
spec = importlib.util.spec_from_file_location("s1_repair_target", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
out = {"classes": 0, "calls": 0, "faults": [], "notes": []}
def emit():
    print(json.dumps(out), flush=True)
try:
    spec.loader.exec_module(mod)
except BaseException as exc:
    out["faults"].append("import: %s: %s" % (type(exc).__name__, exc))
    emit(); raise SystemExit(0)
SKIP = {"mainloop", "run", "quit", "destroy", "exit"}
MASTER = {"master", "parent", "root", "window", "win", "frame", "container", "toplevel"}
ROOT = tkinter.Tk()
class Arg:
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Arg()
    def __call__(self, *a, **k): return Arg()
    def __getitem__(self, key): return Arg()
    def __iter__(self): return iter(())
    def __len__(self): return 0
    def __bool__(self): return False
    def __int__(self): return 0
    __index__ = __int__
    def __float__(self): return 0.0
    def __str__(self): return ""
class _Slow(BaseException):
    pass
def positional(fn):
    try:
        ps = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return []
    return [p for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
def required(fn):
    return [p for p in positional(fn)[1:] if p.default is p.empty]
def event_for(widget):
    e = tkinter.Event()
    for name in ("x", "y", "x_root", "y_root", "num", "delta", "state", "keycode", "width", "height"):
        setattr(e, name, 0)
    e.char, e.keysym, e.type, e.widget = "", "", "4", widget
    return e
def call(label, me, fn, *args):
    # None when it ran or failed on something not judged; else (kind, text) with kind "fault",
    # "self" (AttributeError on the instance) or "arg" (AttributeError on an argument passed)
    out["calls"] += 1
    deadline = time.monotonic() + 5
    def tracer(frame, event, arg):
        if time.monotonic() > deadline:
            raise _Slow()
        return tracer
    sys.settrace(tracer)
    try:
        fn(*args)
    except _Slow:
        out["notes"].append("%s did not return within 5 s" % label)
    except (NameError, AttributeError) as exc:
        text = "%s: %s: %s" % (label, type(exc).__name__, exc)
        obj = getattr(exc, "obj", None) if isinstance(exc, AttributeError) else None
        if obj is not None and any(obj is a for a in args):
            return ("arg", text)
        if obj is not None and obj is me:
            return ("self", text)
        return ("fault", text)
    except SystemExit:
        out["notes"].append("%s exited" % label)
    except Exception as exc:
        out["notes"].append("%s: %s" % (label, type(exc).__name__))
    finally:
        sys.settrace(None)
    return None
classes = [c for c in vars(mod).values() if inspect.isclass(c) and c.__module__ == mod.__name__]
bases = {b for c in classes for b in c.__mro__[1:]}
for cls in classes:
    name = cls.__name__
    if cls in bases:
        out["notes"].append("%s: built through the classes that derive from it" % name); continue
    params = positional(cls.__init__)[1:]
    need = [p for p in params if p.default is p.empty]
    if len(need) > 1:
        out["notes"].append("%s: __init__ takes %d arguments, not built" % (name, len(need))); continue
    args = [ROOT if p.name in MASTER else Arg() for p in need]
    kwargs = {p.name: ROOT for p in params if p.default is not p.empty and p.name in MASTER}
    try:
        obj = cls(*args, **kwargs)
    except (NameError, AttributeError) as exc:
        o = getattr(exc, "obj", None) if isinstance(exc, AttributeError) else None
        if o is not None and any(o is a for a in args):
            out["notes"].append("%s(): %s on its argument, not built" % (name, type(exc).__name__)); continue
        out["faults"].append("%s(): %s: %s" % (name, type(exc).__name__, exc)); emit(); continue
    except BaseException as exc:
        out["notes"].append("%s(): %s, not built" % (name, type(exc).__name__)); continue
    out["classes"] += 1
    found = {}
    for k in cls.__mro__:
        if k in classes:
            for m, f in vars(k).items():
                if inspect.isfunction(f) and not m.startswith("_") and m not in SKIP and m not in found:
                    found[m] = f
    methods = sorted((f.__code__.co_firstlineno, m, f) for m, f in found.items())
    again = []
    for _, m, f in methods:
        bound, k = getattr(obj, m), len(required(f))
        if k == 0:
            tries = [("%s.%s()" % (name, m), ())]
        elif k == 1:
            tries = [("%s.%s(%d)" % (name, m, i), (i,)) for i in range(9)]
        else:
            continue
        results = [(label, a, call(label, obj, bound, *a)) for label, a in tries]
        if k == 1 and all(r and r[0] == "arg" for _, _, r in results):
            label = "%s.%s(<event>)" % (name, m)
            results = [(label, None, call(label, obj, bound, event_for(obj)))]
        for label, a, r in results:
            if r and r[0] == "fault":
                out["faults"].append(r[1])
            elif r and r[0] == "self":
                again.append((label, bound, a))
    for label, bound, a in again:
        r = call(label, obj, bound, *(a if a is not None else (event_for(obj),)))
        if r and r[0] in ("fault", "self"):
            out["faults"].append(r[1])
    emit()
emit()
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
    if r.returncode == EMPTY_EXIT and EMPTY_LINE in r.stderr:
        return False, "running it with no arguments reaches the event loop with no widget placed on any window"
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
    """(string lines, continuation lines) of *text*, by a scan that knows comments, quotes,
    backslashes and brackets and needs no valid code: the 1-based numbers of the lines inside a
    string literal that spans lines (its first line excluded), and of the lines that continue a
    statement (inside an open bracket, or after a line ending in a backslash). A one-line string
    left open ends at its line's end."""
    inside: set[int] = set()
    cont: set[int] = set()
    i, n, line, depth = 0, len(text), 1, 0
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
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
    return inside, cont - inside


def _string_lines(text: str) -> set[int]:
    """The string lines of _scan."""
    return _scan(text)[0]


def _decorators(lines: list[str], i: int, indent: str, cont: set[int]) -> list[str] | None:
    """AST dumps of the decorators above line *i* (0-based) at *indent*, each a statement that
    starts with `@` at *indent* and may continue over lines (*cont*: 1-based continuation
    lines); blank and comment lines between them are skipped. None when they do not compile on
    their own."""
    k = i
    while k > 0 and (lines[k - 1].startswith(indent + "@") or k in cont or not _is_code(lines[k - 1])):
        k -= 1
    while k < i and not lines[k].startswith(indent + "@"):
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


def _def_blocks(text: str) -> list[dict]:
    """Every def and class in *text* (which need not parse) outside string literals: its class
    path, its code-line count, its AST dump without decorators when its block compiles on its
    own (else None), and its decorators (see _decorators). Only a line that starts a statement
    (see _scan) can open a def, end a block or close a class."""
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    strings, cont = _scan(text)
    stack: list[tuple[int, str]] = []
    blocks = []
    for i, line in enumerate(lines):
        if i + 1 in strings or i + 1 in cont or not _is_code(line):
            continue
        lead = line[:len(line) - len(line.lstrip())]
        indent = len(lead.expandtabs(4))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        m = DEF_SHAPE.match(line) or _header_typo(line)
        if not m:
            continue
        qual = ".".join([n for _, n in stack] + [m.group(3)])
        j = i + 1
        while j < len(lines) and not (j + 1 not in strings and j + 1 not in cont and _is_code(lines[j])
                                      and len(lines[j]) - len(lines[j].lstrip()) <= len(m.group(1))):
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
                       "decorators": _decorators(lines, i, m.group(1), cont)})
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


def check_probe(app: Path, record: dict) -> tuple[bool, str]:
    """See the module doc (`probe`)."""
    tmp = _probe_dir(app)
    problems, built, calls, slow = [], 0, 0, 0
    try:
        probe = tmp / "repair_probe.py"
        probe.write_text(_REPAIR_PROBE, encoding="utf-8")
        for name in record["files"]:
            if not (app / name).is_file():
                problems.append(f"{name}: deleted")
                continue
            r = run_headless(probe, [str(app / name)], cwd=app, timeout=300, window="probe")
            _real_tk_or_raise(r)
            line = (r.stdout.strip().splitlines() or [""])[-1]
            try:
                res = json.loads(line)
            except ValueError:
                tail = (r.stderr.strip().splitlines() or ["no output"])[-1]
                problems.append(f"{name}: probe exit {r.returncode}: {tail[:160]}")
                continue
            built, calls = built + res["classes"], calls + res["calls"]
            slow += sum("did not return" in n for n in res["notes"])
            problems += [f"{name}: {f[:160]}" for f in res["faults"][:3]]
            if r.returncode == 124:
                problems.append(f"{name}: probe timed out after {res['calls']} calls")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    detail = "; ".join(problems) or (f"{built} classes built, {calls} method calls, no NameError or AttributeError"
                                     + (f" ({slow} calls stopped after 5 s)" if slow else ""))
    return (not problems, detail)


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
    Every edit, patch and write adds the text the model wrote. An edit whose replaced text is
    in no seen text fails the check, unless it is undetermined: it is in undetermined text, an
    earlier tool result that touched that file was cut in the log (a drifted read_file of it; a
    result of a call with that file as its path; a result with no fixture file as its path that
    names the file in a `## name` line or holds one of its lines), or a search_replace call
    could have changed it. A failed edit tool result (edit_file, edit_files, patch_file,
    search_replace) fails the check, as does a final event that is not a success."""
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
             "trim_unknown": 0}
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
        if kind == "turn":
            arrive()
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
                  ("probe", lambda: check_probe(app, record))]
    elif not (app / args.file).is_file():
        report["file"] = args.file
        checks = [("file", lambda: (False, f"{args.file} is missing from {app}"))]
    else:
        report["file"] = args.file
        checks = [("compile", lambda: check_compile(app)),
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
