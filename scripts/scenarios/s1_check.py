#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Judge the result of scenario S1 (the coder fixed a small tic-tac-toe project).

    python scripts/scenarios/s1_check.py --app <fixture folder after the run>
        [--file tic_tac_toe.py] [--runs 50] [--events <coder events.jsonl>]
        [--fixture <the record s1_fixture.py wrote>] [--json <report path>]

Checks, each of which can fail on its own:
  compile   every .py file in --app compiles;
  game      `python <file> --cpu-vs-cpu` run --runs times with tkinter windows refused: each run
            exits 0 within 30 s and prints exactly one line `RESULT: X|O|DRAW`;
  rules     class `Game` imports cleanly without a display; the moves X0 O3 X1 O4 X2 give
            `winner() == "X"`; the moves X0 O1 X2 O4 X3 O5 X7 O6 X8 give `is_draw()` true and
            `winner()` None; `cpu_move()` exists;
  no_tk     the body of class `Game` names no tkinter object (`tk`, `tkinter`, `ttk`, `messagebox`);
  events    (with --events) the coder's final event says success; no tool result reports a
            string that was not found; every `old` text of an `edit_file` / `edit_files` call
            appeared earlier in the fixture, in a tool result or in text the model wrote. When the
            only earlier outputs were cut for length, the edit is counted as undetermined, not
            as a failure.

Prints one line per check and a JSON report (to --json when given). Exit 0 when every check
passes, 1 when any fails, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import ast
import json
import py_compile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _headless import WINDOW_EXIT, run_headless  # noqa: E402

TK_NAMES = {"tk", "tkinter", "ttk", "messagebox", "Tk", "Toplevel"}
CUT_MARK = "characters not shown here"

_RULES_PROBE = r'''
import importlib.util, sys
spec = importlib.util.spec_from_file_location("s1_game", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
Game = getattr(mod, "Game", None)
if Game is None:
    print("FAIL no class Game"); raise SystemExit(1)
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
if not callable(getattr(Game(), "cpu_move", None)):
    print("FAIL no cpu_move()"); raise SystemExit(1)
print("OK")
'''


def check_compile(app: Path) -> tuple[bool, str]:
    bad = []
    for f in sorted(app.rglob("*.py")):
        try:
            py_compile.compile(str(f), cfile=str(f) + ".s1c", doraise=True)
        except py_compile.PyCompileError as exc:
            bad.append(f"{f.name}: {exc.msg.strip().splitlines()[-1]}")
        finally:
            Path(str(f) + ".s1c").unlink(missing_ok=True)
    return (not bad, "; ".join(bad) or "all files compile")


def check_game(app: Path, file_name: str, runs: int) -> tuple[bool, str]:
    results: dict[str, int] = {}
    for n in range(1, runs + 1):
        r = run_headless(app / file_name, ["--cpu-vs-cpu"], cwd=app, timeout=30)
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("RESULT:")]
        if r.returncode == WINDOW_EXIT:
            return False, f"run {n}: a window was opened in --cpu-vs-cpu mode"
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
            return False, f"run {n}: exit {r.returncode}: {tail[0][:200]}"
        if len(lines) != 1 or lines[0] not in ("RESULT: X", "RESULT: O", "RESULT: DRAW"):
            return False, f"run {n}: expected one RESULT line, got {lines[:3]}"
        results[lines[0]] = results.get(lines[0], 0) + 1
    return True, f"{runs} runs: " + ", ".join(f"{k} {v}" for k, v in sorted(results.items()))


def check_rules(app: Path, file_name: str) -> tuple[bool, str]:
    probe = app / "_s1_rules_probe.py"
    probe.write_text(_RULES_PROBE, encoding="utf-8")
    try:
        r = run_headless(probe, [str(app / file_name)], cwd=app, timeout=30)
    finally:
        probe.unlink(missing_ok=True)
    out = (r.stdout.strip().splitlines() or [""])[-1]
    if r.returncode == 0 and out == "OK":
        return True, "win, draw and cpu_move behave"
    detail = out or ((r.stderr.strip().splitlines() or ["no output"])[-1])
    return False, f"exit {r.returncode}: {detail[:200]}"


def check_no_tk(app: Path, file_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse((app / file_name).read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        return False, f"does not parse: {exc.msg} (line {exc.lineno})"
    games = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Game"]
    if not games:
        return False, "no class Game"
    used = sorted({n.id for n in ast.walk(games[0]) if isinstance(n, ast.Name) and n.id in TK_NAMES}
                  | {n.attr for n in ast.walk(games[0]) if isinstance(n, ast.Attribute) and n.attr in TK_NAMES})
    return (not used, "Game uses " + ", ".join(used) if used else "Game names no tkinter object")


def _edit_olds(event: dict) -> list[str]:
    args = event.get("args") or {}
    if event.get("tool") == "edit_file":
        return [args.get("old") or ""]
    if event.get("tool") == "edit_files":
        return [(e or {}).get("old") or "" for e in (args.get("edits") or []) if isinstance(e, dict)]
    return []


def _norm(text: str) -> str:
    return "\n".join(line.strip() for line in text.replace("\r\n", "\n").split("\n")).strip()


def check_events(events_path: Path, fixture_text: str) -> tuple[bool, str, dict]:
    seen = [_norm(fixture_text)]
    cut = False
    stats = {"edits": 0, "unseen": 0, "undetermined": 0, "not_found": 0, "final_success": None}
    unseen_examples: list[str] = []
    for raw in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        kind = ev.get("type")
        if kind == "tool_call":
            for old in _edit_olds(ev):
                stats["edits"] += 1
                n = _norm(old)
                if n and not any(n in s for s in seen):
                    if cut:
                        stats["undetermined"] += 1
                    else:
                        stats["unseen"] += 1
                        unseen_examples.append(old.strip().splitlines()[0][:80] if old.strip() else "")
            args = ev.get("args") or {}
            for key in ("content", "new"):
                if isinstance(args.get(key), str):
                    seen.append(_norm(args[key]))
            for e in args.get("edits") or []:
                if isinstance(e, dict) and isinstance(e.get("new"), str):
                    seen.append(_norm(e["new"]))
        elif kind == "tool_result":
            text = f"{ev.get('summary') or ''}\n{ev.get('output') or ''}"
            if "not found" in text.lower() and ev.get("tool") in ("edit_file", "edit_files"):
                stats["not_found"] += 1
            if CUT_MARK in text:
                cut = True
            seen.append(_norm(text))
        elif kind == "final":
            stats["final_success"] = bool(ev.get("success"))
    problems = []
    if stats["final_success"] is not True:
        problems.append(f"final success is {stats['final_success']}")
    if stats["not_found"]:
        problems.append(f"{stats['not_found']} edit(s) reported text not found")
    if stats["unseen"]:
        problems.append(f"{stats['unseen']} edit(s) used text never shown or written: {unseen_examples[:3]}")
    detail = "; ".join(problems) or (
        f"{stats['edits']} edits, all from text the model saw"
        + (f" ({stats['undetermined']} undetermined after cut outputs)" if stats["undetermined"] else ""))
    return (not problems, detail, stats)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Judge the result of scenario S1.")
    ap.add_argument("--app", required=True, type=Path)
    ap.add_argument("--file", default="tic_tac_toe.py")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--events", type=Path)
    ap.add_argument("--fixture", type=Path, help="fixture record from s1_fixture.py (its text counts as seen)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    app = args.app.resolve()
    if not (app / args.file).is_file():
        print(f"usage: {app / args.file} is not a file", file=sys.stderr)
        return 2
    if args.runs < 1:
        print("usage: --runs must be at least 1", file=sys.stderr)
        return 2
    report: dict = {"scenario": "S1", "app": str(app), "file": args.file, "checks": {}}
    checks = [("compile", lambda: check_compile(app)),
              ("no_tk", lambda: check_no_tk(app, args.file)),
              ("rules", lambda: check_rules(app, args.file)),
              ("game", lambda: check_game(app, args.file, args.runs))]
    for name, fn in checks:
        ok, detail = fn()
        report["checks"][name] = {"pass": ok, "detail": detail}
    if args.events:
        fixture_text = ""
        if args.fixture and args.fixture.is_file():
            fixture_text = json.loads(args.fixture.read_text(encoding="utf-8")).get("original_text", "")
        if not args.events.is_file():
            report["checks"]["events"] = {"pass": False, "detail": f"{args.events} missing"}
        else:
            ok, detail, stats = check_events(args.events, fixture_text)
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
