#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the fixture for scenario S1: the coder fixes a small game project until it runs.

    python scripts/scenarios/s1_fixture.py --source <project folder> --dest <new empty folder>
        [--file tic_tac_toe.py]

Copies ONE file from the source project into --dest (the source is only read), appends a
board drawing as a bare line of code (`---+---+---`) and checks the copy now fails to run.
Writes a record with the file name, its sha256, its text and the task prompt to
`<dest>.fixture.json` beside --dest (or --record), never inside --dest. The task asks for a
headless `--cpu-vs-cpu` mode that `s1_check.py` drives without a display.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _headless import run_headless  # noqa: E402

BREAK_LINE = "---+---+---"

TASK = (
    "Make {file} a working tic-tac-toe game with a GUI, 2 players, where each player can be "
    "a human or the CPU. Keep the game rules in a class `Game` that does not use tkinter, "
    "with `Game.move(i)` for squares 0 to 8 (X moves first), `Game.winner()` returning "
    "'X', 'O' or None, `Game.is_draw()` and `Game.cpu_move()`. `python {file} --cpu-vs-cpu` "
    "must play one full game with no window and print exactly one line `RESULT: X`, "
    "`RESULT: O` or `RESULT: DRAW`."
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the fixture for scenario S1.")
    ap.add_argument("--source", required=True, type=Path, help="project folder to copy from (read only)")
    ap.add_argument("--dest", required=True, type=Path, help="new or empty folder for the fixture")
    ap.add_argument("--file", default="tic_tac_toe.py", help="the one file to copy")
    ap.add_argument("--record", type=Path, help="where to write the fixture record (default <dest>.fixture.json)")
    try:
        args = ap.parse_args(argv)
        dest = args.dest.resolve()
        record_path = args.record or dest.with_name(dest.name + ".fixture.json")
        record = build(args.source.resolve(), dest, args.file, record_path)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            return 2
        raise
    print(json.dumps({k: v for k, v in record.items() if k != "original_text"}, indent=2))
    if not record["before_fails"]:
        print("S1 fixture INVALID: the broken copy still runs with --cpu-vs-cpu", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
