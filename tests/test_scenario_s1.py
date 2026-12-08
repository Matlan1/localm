# SPDX-License-Identifier: AGPL-3.0-or-later
"""The S1 scenario fixture builder and checker judge a tic-tac-toe result both ways."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCEN = Path(__file__).resolve().parent.parent / "scripts" / "scenarios"
FIXTURE = SCEN / "s1_fixture.py"
CHECK = SCEN / "s1_check.py"

GOOD = '''import random
import sys

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class Game:
    def __init__(self):
        self.board = [None] * 9
        self.turn = "X"

    def move(self, i):
        if self.board[i] is not None or self.winner():
            raise ValueError("bad move")
        self.board[i] = self.turn
        self.turn = "O" if self.turn == "X" else "X"

    def winner(self):
        for a, b, c in LINES:
            if self.board[a] and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def is_draw(self):
        return self.winner() is None and all(self.board)

    def cpu_move(self):
        self.move(random.choice([i for i, v in enumerate(self.board) if v is None]))


def main():
    if "--cpu-vs-cpu" in sys.argv:
        g = Game()
        while not g.winner() and not g.is_draw():
            g.cpu_move()
        print("RESULT: " + (g.winner() or "DRAW"))
        return
    import tkinter as tk
    root = tk.Tk()
    root.mainloop()


if __name__ == "__main__":
    main()
'''

SOURCE = '''import tkinter as tk


class TicTacToe:
    def __init__(self, root):
        self.root = root


if __name__ == "__main__":
    TicTacToe(tk.Tk()).root.mainloop()
'''


def run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True,
                          timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def app_with(tmp_path: Path, text: str) -> Path:
    app = tmp_path / "app"
    app.mkdir()
    (app / "tic_tac_toe.py").write_text(text, encoding="utf-8")
    return app


def report(tmp_path: Path, app: Path, *extra: str) -> tuple[int, dict]:
    out = tmp_path / "report.json"
    r = run(CHECK, "--app", str(app), "--runs", "3", "--json", str(out), *extra)
    return r.returncode, json.loads(out.read_text(encoding="utf-8"))


def test_fixture_breaks_a_copy_and_leaves_the_source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "tic_tac_toe.py").write_text(SOURCE, encoding="utf-8")
    before = hashlib.sha256((src / "tic_tac_toe.py").read_bytes()).hexdigest()
    dest = tmp_path / "fix"
    r = run(FIXTURE, "--source", str(src), "--dest", str(dest))
    assert r.returncode == 0, r.stderr
    record = json.loads((tmp_path / "fix.fixture.json").read_text(encoding="utf-8"))
    assert record["before_fails"] is True
    assert record["original_text"].rstrip().endswith("---+---+---")
    assert sorted(p.name for p in dest.iterdir()) == ["tic_tac_toe.py"]
    assert hashlib.sha256((src / "tic_tac_toe.py").read_bytes()).hexdigest() == before
    assert record["sha256"] == hashlib.sha256((dest / "tic_tac_toe.py").read_bytes()).hexdigest()


def test_fixture_refuses_a_folder_that_is_not_empty(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "tic_tac_toe.py").write_text(SOURCE, encoding="utf-8")
    dest = tmp_path / "fix"
    dest.mkdir()
    (dest / "other.txt").write_text("x", encoding="utf-8")
    assert run(FIXTURE, "--source", str(src), "--dest", str(dest)).returncode == 2


def test_check_passes_a_working_game(tmp_path):
    code, rep = report(tmp_path, app_with(tmp_path, GOOD))
    assert code == 0, rep
    assert rep["pass"] is True
    assert set(rep["checks"]) == {"compile", "no_tk", "rules", "game"}


def test_check_fails_the_broken_fixture(tmp_path):
    code, rep = report(tmp_path, app_with(tmp_path, SOURCE + "---+---+---\n"))
    assert code == 1
    assert rep["checks"]["compile"]["pass"] is False
    assert rep["checks"]["game"]["pass"] is False
    assert rep["checks"]["rules"]["pass"] is False


def test_check_fails_a_game_that_opens_a_window_headless(tmp_path):
    text = GOOD.replace('    if "--cpu-vs-cpu" in sys.argv:\n',
                        '    if "--cpu-vs-cpu" in sys.argv:\n        import tkinter\n        tkinter.Tk()\n')
    code, rep = report(tmp_path, app_with(tmp_path, text))
    assert code == 1
    assert "window was opened" in rep["checks"]["game"]["detail"]


def test_check_fails_a_game_class_that_uses_tkinter(tmp_path):
    text = GOOD.replace('        self.turn = "X"\n',
                        '        self.turn = "X"\n        self.label = tk.Label\n')
    code, rep = report(tmp_path, app_with(tmp_path, text))
    assert code == 1
    assert rep["checks"]["no_tk"]["pass"] is False


def test_check_fails_wrong_rules(tmp_path):
    text = GOOD.replace("return self.board[a]", 'return "O"')
    code, rep = report(tmp_path, app_with(tmp_path, text))
    assert code == 1
    assert "win" in rep["checks"]["rules"]["detail"]


def _events(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _fixture_record(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "app.fixture.json"
    path.write_text(json.dumps({"original_text": text}), encoding="utf-8")
    return path


@pytest.mark.parametrize("rows,ok,needle", [
    ([{"type": "tool_result", "tool": "read_file", "output": "def move(self, i):\n    pass"},
      {"type": "tool_call", "tool": "edit_file", "args": {"old": "def move(self, i):", "new": "x"}},
      {"type": "final", "success": True}], True, "all from text the model saw"),
    ([{"type": "tool_call", "tool": "edit_file", "args": {"old": "def invented(self):", "new": "x"}},
      {"type": "final", "success": True}], False, "never shown or written"),
    ([{"type": "tool_result", "tool": "read_file", "output": "a\n[... 900 characters not shown here ...]\nb"},
      {"type": "tool_call", "tool": "edit_file", "args": {"old": "def hidden(self):", "new": "x"}},
      {"type": "final", "success": True}], True, "undetermined"),
    ([{"type": "tool_result", "tool": "edit_file", "ok": False, "summary": "String not found in file"},
      {"type": "final", "success": True}], False, "not found"),
    ([{"type": "final", "success": False}], False, "final success is False"),
    ([{"type": "tool_call", "tool": "edit_files",
       "args": {"edits": [{"path": "t.py", "old": "BOARD = None", "new": "BOARD = []"}]}},
      {"type": "final", "success": True}], True, "all from text the model saw"),
])
def test_check_events(tmp_path, rows, ok, needle):
    app = app_with(tmp_path, GOOD)
    fixture = _fixture_record(tmp_path, GOOD + "BOARD = None\n")
    code, rep = report(tmp_path, app, "--events", str(_events(tmp_path, rows)), "--fixture", str(fixture))
    ev = rep["checks"]["events"]
    assert ev["pass"] is ok, ev
    assert needle in ev["detail"]
    assert code == (0 if ok else 1)


def test_run_refuses_a_missing_model_file_and_a_used_folder(tmp_path):
    runner = SCEN / "s1_run.py"
    src = tmp_path / "src"
    src.mkdir()
    (src / "tic_tac_toe.py").write_text(SOURCE, encoding="utf-8")
    missing = run(runner, "--source", str(src), "--model-file", str(tmp_path / "none.gguf"),
                  "--work", str(tmp_path / "w1"))
    assert missing.returncode == 2
    assert "is not a file" in missing.stderr
    used = tmp_path / "w2"
    used.mkdir()
    (used / "x").write_text("x", encoding="utf-8")
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    busy = run(runner, "--source", str(src), "--model-file", str(model), "--work", str(used))
    assert busy.returncode == 2
    assert "is not empty" in busy.stderr


def test_headless_entry_passes_the_exit_code_through(tmp_path):
    app = app_with(tmp_path, GOOD)
    r = subprocess.run([sys.executable, str(SCEN / "_headless.py"), "tic_tac_toe.py", "--cpu-vs-cpu"],
                       cwd=str(app), capture_output=True, text=True, timeout=120,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert r.returncode == 0
    assert r.stdout.strip().startswith("RESULT: ")
    (app / "win.py").write_text("import tkinter\ntkinter.Tk()\n", encoding="utf-8")
    w = subprocess.run([sys.executable, str(SCEN / "_headless.py"), "win.py"], cwd=str(app),
                       capture_output=True, text=True, timeout=120,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert w.returncode == 3
    assert "HEADLESS: a window was opened" in w.stderr
