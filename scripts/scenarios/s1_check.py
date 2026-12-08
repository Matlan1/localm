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
            `Tk`, `Toplevel`, or any name the file binds from a tkinter import);
  rules     the file loads without a display; from then on any use of tkinter raises; class
            `Game` plays X0 O3 X1 O4 X2 to `winner() == "X"` and X0 O1 X2 O4 X3 O5 X7 O6 X8 to
            `is_draw()` with `winner()` None; a fresh `Game` played only by `cpu_move()` ends (a
            winner or a draw) after 5 to 9 calls;
  game      `python <file> --cpu-vs-cpu` run --runs times with tkinter windows refused: each run
            exits 0 within 30 s, prints exactly one line `RESULT: X|O|DRAW`, opens no window
            (a window ends the run at once, whatever the program catches) and calls the file's
            `cpu_move` at least 5 times.

Profile `repair` (needs --fixture) adds:
  kept      every fixture file still exists, still defines every def and class its fixture
            text named, and keeps at least 90% of its lines;
  probe     each fixture file imports with tkinter stood in, every class whose __init__ takes
            at most one argument is built around a stand-in widget, and every public method
            runs (no-argument methods once, one-argument methods with 0 to 8); a NameError or
            AttributeError anywhere fails it.

Probe scripts run from a temporary folder beside --app, never inside it.
Prints one line per check and a JSON report (to --json when given). Exit 0 when every check
passes, 1 when any fails, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _headless import WINDOW_EXIT, run_headless  # noqa: E402

TK_NAMES = {"tk", "tkinter", "ttk", "messagebox", "Tk", "Toplevel"}
CUT_MARK = "characters not shown here"
EDIT_TOOLS = ("edit_file", "edit_files", "patch_file")
MIN_CPU_CALLS = 5

_RULES_PROBE = r'''
import importlib.util, sys, tkinter
spec = importlib.util.spec_from_file_location("s1_game", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tkinter._s1_strict[0] = True
Game = getattr(mod, "Game", None)
if Game is None:
    print("FAIL no class Game"); raise SystemExit(1)
try:
    g = Game()
    for i in (0, 3, 1, 4, 2):
        g.move(i)
    if g.winner() != "X":
        print("FAIL win: winner() was %r after X0 O3 X1 O4 X2" % (g.winner(),)); raise SystemExit(1)
    d = Game()
    for i in (0, 1, 2, 4, 3, 5, 7, 6, 8):
        d.move(i)
    if d.winner() is not None or not d.is_draw():
        print("FAIL draw: winner()=%r is_draw()=%r" % (d.winner(), d.is_draw())); raise SystemExit(1)
    c = Game()
    calls = 0
    while not (c.winner() or c.is_draw()) and calls < 10:
        c.cpu_move()
        calls += 1
    if not (c.winner() or c.is_draw()) or not 5 <= calls <= 9:
        print("FAIL cpu: a game played by cpu_move() alone did not end after 5 to 9 calls (%d calls)" % calls)
        raise SystemExit(1)
except RuntimeError as exc:
    if str(exc) == "tkinter used":
        print("FAIL tkinter: Game used tkinter"); raise SystemExit(1)
    raise
print("OK")
'''

_REPAIR_PROBE = r'''
import importlib.util, inspect, json, sys, tkinter
spec = importlib.util.spec_from_file_location("s1_repair_target", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
out = {"classes": 0, "calls": 0, "faults": [], "notes": []}
try:
    spec.loader.exec_module(mod)
except BaseException as exc:
    out["faults"].append("import: %s: %s" % (type(exc).__name__, exc))
    print(json.dumps(out)); raise SystemExit(0)
SKIP = {"mainloop", "run", "quit", "destroy", "exit"}
def required(fn):
    ps = list(inspect.signature(fn).parameters.values())[1:]
    return [p for p in ps if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
def call(label, fn, *args):
    out["calls"] += 1
    try:
        fn(*args)
    except (NameError, AttributeError) as exc:
        out["faults"].append("%s: %s: %s" % (label, type(exc).__name__, exc))
    except SystemExit:
        out["notes"].append("%s opened a window" % label)
    except Exception as exc:
        out["notes"].append("%s: %s" % (label, type(exc).__name__))
for name, cls in vars(mod).items():
    if not inspect.isclass(cls) or cls.__module__ != mod.__name__:
        continue
    need = required(cls.__init__) if "__init__" in vars(cls) else []
    if len(need) > 1:
        out["notes"].append("%s: __init__ takes %d arguments, not built" % (name, len(need))); continue
    try:
        obj = cls(*([tkinter.Frame()] * len(need)))
    except (NameError, AttributeError) as exc:
        out["faults"].append("%s(): %s: %s" % (name, type(exc).__name__, exc)); continue
    except BaseException as exc:
        out["notes"].append("%s(): %s, not built" % (name, type(exc).__name__)); continue
    out["classes"] += 1
    methods = sorted((f.__code__.co_firstlineno, m, f) for m, f in vars(cls).items()
                     if inspect.isfunction(f) and not m.startswith("_") and m not in SKIP)
    for _, m, f in methods:
        bound, k = getattr(obj, m), len(required(f))
        if k == 0:
            call("%s.%s()" % (name, m), bound)
        elif k == 1:
            for i in range(9):
                call("%s.%s(%d)" % (name, m, i), bound, i)
print(json.dumps(out))
'''
DEF_RE = re.compile(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+([A-Za-z_]\w*)", re.M)
COUNT_RE = re.compile(r"HEADLESS: calls cpu_move=(\d+)")


def _probe_dir(app: Path) -> Path:
    """A new temporary folder beside *app* for probe scripts."""
    return Path(tempfile.mkdtemp(prefix="_s1_probe_", dir=str(app.parent)))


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
        r = run_headless(app / file_name, ["--cpu-vs-cpu"], cwd=app, timeout=30, count_calls="cpu_move")
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("RESULT:")]
        if r.returncode == WINDOW_EXIT and "HEADLESS: a window was opened" in r.stderr:
            return False, f"run {n}: a window was opened in --cpu-vs-cpu mode"
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
            return False, f"run {n}: exit {r.returncode}: {tail[0][:200]}"
        if len(lines) != 1 or lines[0] not in ("RESULT: X", "RESULT: O", "RESULT: DRAW"):
            return False, f"run {n}: expected one RESULT line, got {lines[:3]}"
        m = COUNT_RE.search(r.stderr)
        calls = int(m.group(1)) if m else 0
        if calls < MIN_CPU_CALLS:
            return False, f"run {n}: cpu_move was called {calls} times; a game played by cpu_move needs at least 5"
        counts.append(calls)
        results[lines[0]] = results.get(lines[0], 0) + 1
    return True, (f"{runs} runs: " + ", ".join(f"{k} {v}" for k, v in sorted(results.items()))
                  + f"; cpu_move calls per run {min(counts)} to {max(counts)}")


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
        return True, "win, draw and a cpu_move-only game behave; Game uses no tkinter"
    detail = out or ((r.stderr.strip().splitlines() or ["no output"])[-1])
    return False, f"exit {r.returncode}: {detail[:200]}"


def _tk_bound_names(tree: ast.AST) -> set[str]:
    """Every name the module binds from a tkinter import, plus TK_NAMES."""
    names = set(TK_NAMES)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in ("tkinter", "_tkinter"):
                    names.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in ("tkinter", "_tkinter"):
            names.update(a.asname or a.name for a in n.names)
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


def _defined(tree: ast.AST) -> set[str]:
    return {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def check_kept(app: Path, record: dict) -> tuple[bool, str]:
    """Every file of the fixture is still there and still defines every def and class its
    fixture text named, and keeps at least 90% of its lines."""
    problems = []
    for name, entry in record["files"].items():
        path = app / name
        if not path.is_file():
            problems.append(f"{name}: deleted")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            have = _defined(ast.parse(text))
        except SyntaxError as exc:
            problems.append(f"{name}: does not parse ({exc.msg}, line {exc.lineno})")
            continue
        missing = sorted(set(DEF_RE.findall(entry["text"])) - have)
        if missing:
            problems.append(f"{name}: lost {', '.join(missing[:5])}")
        before, after = len(entry["text"].splitlines()), len(text.splitlines())
        if after < 0.9 * before:
            problems.append(f"{name}: {after} lines left of {before}")
    return (not problems, "; ".join(problems) or f"{len(record['files'])} files keep every def, class and line count")


def check_probe(app: Path, record: dict) -> tuple[bool, str]:
    """Each fixture file imports without a display, its classes build around stand-in widgets
    and every public method runs (no-argument methods once, one-argument methods with 0 to 8)
    with no NameError or AttributeError."""
    tmp = _probe_dir(app)
    problems, built, calls = [], 0, 0
    try:
        probe = tmp / "repair_probe.py"
        probe.write_text(_REPAIR_PROBE, encoding="utf-8")
        for name in record["files"]:
            if not (app / name).is_file():
                problems.append(f"{name}: deleted")
                continue
            r = run_headless(probe, [str(app / name)], cwd=app, timeout=60, window="raise")
            line = (r.stdout.strip().splitlines() or [""])[-1]
            try:
                res = json.loads(line)
            except ValueError:
                tail = (r.stderr.strip().splitlines() or ["no output"])[-1]
                problems.append(f"{name}: probe exit {r.returncode}: {tail[:160]}")
                continue
            built, calls = built + res["classes"], calls + res["calls"]
            problems += [f"{name}: {f[:160]}" for f in res["faults"][:3]]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    detail = "; ".join(problems) or f"{built} classes built, {calls} method calls, no NameError or AttributeError"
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


def _shown_slice(text: str, args: dict) -> str:
    """The part of *text* a read_file call with these args returns (1-based offset, limit)."""
    lines = text.replace("\r\n", "\n").split("\n")
    try:
        start = max(1, int(args.get("offset") or 1))
        limit = int(args["limit"]) if args.get("limit") else len(lines)
    except (TypeError, ValueError):
        return text
    return "\n".join(lines[start - 1:start - 1 + limit])


def check_events(events_path: Path, fixture_files: dict[str, str], task: str) -> tuple[bool, str, dict]:
    """The coder's events against what the model was shown.

    Seen text starts as the task only. A read_file call adds the fixture text of that file (the
    slice its offset and limit select), since the model receives the whole output even where
    the event log cuts it; every tool result adds its logged text; every edit, patch and
    write adds the text the model wrote. An edit whose replaced text is in no seen text fails
    the check, unless a tool result for the same file was cut in the log (then it is counted
    as undetermined). A failed edit_file, edit_files or patch_file result fails the check, as
    does a final event that is not a success."""
    seen = [_norm(task)]
    call_path: dict[str, str] = {}
    cut_paths: set[str] = set()
    stats = {"edits": 0, "unseen": 0, "undetermined": 0, "failed_edits": 0, "final_success": None}
    unseen_examples: list[str] = []
    for raw in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind, tool = ev.get("type"), ev.get("tool")
        if kind == "tool_call":
            raw_args = ev.get("args")
            args: dict = raw_args if isinstance(raw_args, dict) else {}
            path = _base(args.get("path"))
            if ev.get("call_id") is not None and path:
                call_path[str(ev["call_id"])] = path
            if tool == "read_file" and path in fixture_files:
                seen.append(_norm(_shown_slice(fixture_files[path], args)))
            for p, old, new in _edits(ev):
                stats["edits"] += 1
                n = _norm(old)
                if n and not any(n in s for s in seen):
                    if p in cut_paths:
                        stats["undetermined"] += 1
                    else:
                        stats["unseen"] += 1
                        unseen_examples.append(old.strip().splitlines()[0][:80] if old.strip() else "")
                seen.append(_norm(new))
            if isinstance(args.get("content"), str):
                seen.append(_norm(args["content"]))
        elif kind == "tool_result":
            text = f"{ev.get('summary') or ''}\n{ev.get('output') or ''}"
            if tool in EDIT_TOOLS and ev.get("ok") is False:
                stats["failed_edits"] += 1
            if CUT_MARK in text and str(ev.get("call_id")) in call_path:
                cut_paths.add(call_path[str(ev["call_id"])])
            seen.append(_norm(text))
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
        + (f" ({stats['undetermined']} undetermined after cut outputs of the same file)" if stats["undetermined"] else ""))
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
    if args.profile == "game" and not (app / args.file).is_file():
        print(f"usage: {app / args.file} is not a file", file=sys.stderr)
        return 2
    if args.runs < 1:
        print("usage: --runs must be at least 1", file=sys.stderr)
        return 2
    report: dict = {"scenario": "S1", "profile": args.profile, "app": str(app), "checks": {}}
    if args.profile == "repair":
        checks = [("compile", lambda: check_compile(app)),
                  ("kept", lambda: check_kept(app, record)),
                  ("probe", lambda: check_probe(app, record))]
    else:
        report["file"] = args.file
        checks = [("compile", lambda: check_compile(app)),
                  ("no_tk", lambda: check_no_tk(app, args.file)),
                  ("rules", lambda: check_rules(app, args.file)),
                  ("game", lambda: check_game(app, args.file, args.runs))]
    for name, fn in checks:
        ok, detail = fn()
        report["checks"][name] = {"pass": ok, "detail": detail}
    if args.events:
        if not args.events.is_file():
            report["checks"]["events"] = {"pass": False, "detail": f"{args.events} missing"}
        else:
            ok, detail, stats = check_events(args.events, _fixture_files(record, args.file), record.get("task", ""))
            report["checks"]["events"] = {"pass": ok, "detail": detail, "stats": stats}
    report["pass"] = all(c["pass"] for c in report["checks"].values())
    for name, c in report["checks"].items():
        print(f"{'PASS' if c['pass'] else 'FAIL'} {name}: {c['detail']}")
    print(f"S1 {'PASS' if report['pass'] else 'FAIL'}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
