#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the fixture for scenario S1: the coder fixes a small game project until it runs.

    python scripts/scenarios/s1_fixture.py --source <project folder> --dest <new empty folder>
        [--profile game|repair] [--file tic_tac_toe.py] [--task <text>] [--record <path>]

Profile `game` (default): copies ONE file (--file) from the source project into --dest,
appends a board drawing as a bare line of code (`---+---+---`) and checks the copy now fails
to run. The task asks for a headless `--cpu-vs-cpu` mode that `s1_check.py` drives without a
display.

Profile `repair`: copies every top-level `.py` file of the source byte for byte (line endings
kept) and checks at least one of them fails to compile. The task (default
`find and fix syntax errors`) asks the coder to repair them.

The source is only read. Writes a record (profile, files with sha256 and text, the task) to
`<dest>.fixture.json` beside --dest (or --record), never inside --dest.

Exit 0 when the fixture is built and fails as expected, 1 when it does not fail (it is not a
valid fixture), 2 on a usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _headless import run_headless  # noqa: E402

BREAK_LINE = "---+---+---"

TASK = (
    "Make {file} a working tic-tac-toe game with a tkinter GUI, 2 players, where each player "
    "can be a human or the CPU; `python {file}` opens the GUI. Keep the game rules in a class "
    "`Game` that does not use tkinter: `Game.board` is a list of 9 squares, each None, 'X' or "
    "'O'; `Game.move(i)` plays square i (0 to 8, X moves first) and raises ValueError for an "
    "occupied square or a finished game; `Game.winner()` returns 'X', 'O' or None; "
    "`Game.is_draw()`; `Game.cpu_move()` plays one legal move for the player whose turn it is. "
    "`python {file} --cpu-vs-cpu` must play one full game on one Game, making every move with "
    "`Game.cpu_move()`, use no tkinter at all (no window, no message box), and print exactly "
    "one line `RESULT: X`, `RESULT: O` or `RESULT: DRAW` for that game."
)


def build(source: Path, dest: Path, file_name: str, record_path: Path) -> dict:
    src_file = source / file_name
    if not src_file.is_file():
        raise SystemExit(f"usage: {src_file} is not a file")
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"usage: {dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / file_name
    shutil.copyfile(src_file, target)
    text = target.read_text(encoding="utf-8", errors="replace")
    if not text.endswith("\n"):
        text += "\n"
    target.write_text(text + BREAK_LINE + "\n", encoding="utf-8", newline="\n")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    before = run_headless(target, ["--cpu-vs-cpu"], cwd=dest, timeout=30)
    record = {
        "scenario": "S1",
        "profile": "game",
        "file": file_name,
        "sha256": digest,
        "task": TASK.format(file=file_name),
        "original_text": target.read_text(encoding="utf-8"),
        "before_exit": before.returncode,
        "before_fails": before.returncode != 0,
        "before_tail": (before.stdout + before.stderr)[-800:],
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def compiles(text: str, name: str) -> bool:
    """True when *text* compiles as Python source."""
    try:
        compile(text, name, "exec")
    except (SyntaxError, ValueError):
        return False
    return True


def build_repair(source: Path, dest: Path, record_path: Path, task: str) -> dict:
    """Copy every top-level .py file of *source* unchanged into *dest* and record them."""
    files = sorted(p for p in source.glob("*.py") if p.is_file())
    if not files:
        raise SystemExit(f"usage: {source} holds no .py file")
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"usage: {dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    entries = {}
    for src in files:
        data = src.read_bytes()
        (dest / src.name).write_bytes(data)
        text = data.decode("utf-8", errors="replace")
        entries[src.name] = {"sha256": hashlib.sha256(data).hexdigest(), "text": text,
                             "compiles": compiles(text, src.name)}
    broken = sorted(n for n, e in entries.items() if not e["compiles"])
    record = {
        "scenario": "S1",
        "profile": "repair",
        "files": entries,
        "broken": broken,
        "task": task,
        "original_text": "\n".join(e["text"] for e in entries.values()),
        "before_fails": bool(broken),
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the fixture for scenario S1.")
    ap.add_argument("--source", required=True, type=Path, help="project folder to copy from (read only)")
    ap.add_argument("--dest", required=True, type=Path, help="new or empty folder for the fixture")
    ap.add_argument("--profile", choices=("game", "repair"), default="game")
    ap.add_argument("--file", default="tic_tac_toe.py", help="game profile: the one file to copy")
    ap.add_argument("--task", default="find and fix syntax errors", help="repair profile: the task prompt")
    ap.add_argument("--record", type=Path, help="where to write the fixture record (default <dest>.fixture.json)")
    try:
        args = ap.parse_args(argv)
        dest = args.dest.resolve()
        record_path = args.record or dest.with_name(dest.name + ".fixture.json")
        if args.profile == "repair":
            record = build_repair(args.source.resolve(), dest, record_path, args.task)
        else:
            record = build(args.source.resolve(), dest, args.file, record_path)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            return 2
        raise
    shown = {k: v for k, v in record.items() if k not in ("original_text", "files")}
    if "files" in record:
        shown["files"] = {n: {"sha256": e["sha256"], "compiles": e["compiles"]} for n, e in record["files"].items()}
    print(json.dumps(shown, indent=2))
    if not record["before_fails"]:
        what = "no file fails to compile" if args.profile == "repair" else "the broken copy still runs with --cpu-vs-cpu"
        print(f"S1 fixture INVALID: {what}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
