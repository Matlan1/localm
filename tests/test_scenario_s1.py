# SPDX-License-Identifier: AGPL-3.0-or-later
"""The S1 scenario fixture builder and checker judge a tic-tac-toe result both ways."""
from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import json
import re
import subprocess
import sys
import textwrap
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


def board(root):
    import tkinter as tk
    for i in range(9):
        tk.Button(root, text=" ", width=4).grid(row=i // 3, column=i % 3)


def main():
    if "--cpu-vs-cpu" in sys.argv:
        g = Game()
        while not g.winner() and not g.is_draw():
            g.cpu_move()
        print("RESULT: " + (g.winner() or "DRAW"))
        return
    import tkinter as tk
    root = tk.Tk()
    board(root)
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


@functools.cache
def _real_tk() -> bool:
    return _headless_module().real_tk_available()


def _needs_real_tk() -> None:
    """Skip the test when the real tkinter cannot make a window here (no display): the gui
    check runs on it."""
    if not _real_tk():
        pytest.skip("the real tkinter cannot make a window here (no display)")


def report(tmp_path: Path, app: Path, *extra: str) -> tuple[int, dict]:
    _needs_real_tk()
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
    assert set(rep["checks"]) == {"compile", "names", "no_tk", "rules", "gui", "game"}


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
    assert "called tkinter" in rep["checks"]["game"]["detail"]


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


READ = {"type": "tool_call", "tool": "read_file", "args": {"path": "tic_tac_toe.py"}, "call_id": "r1"}


@pytest.mark.parametrize("rows,ok,needle", [
    ([{"type": "tool_result", "tool": "read_file", "output": "def move(self, i):\n    pass"},
      {"type": "tool_call", "tool": "edit_file", "args": {"path": "t.py", "old": "def move(self, i):", "new": "x"}},
      {"type": "final", "success": True}], True, "all from text the model saw"),
    ([{"type": "tool_call", "tool": "edit_file", "args": {"path": "t.py", "old": "def invented(self):", "new": "x"}},
      {"type": "final", "success": True}], False, "never shown or written"),
    ([{"type": "tool_call", "tool": "grep", "args": {"path": "tic_tac_toe.py"}, "call_id": "g1"},
      {"type": "tool_result", "tool": "grep", "call_id": "g1", "output": "a\n[... 900 characters not shown here ...]\nb"},
      {"type": "tool_call", "tool": "edit_file", "args": {"path": "tic_tac_toe.py", "old": "def hidden(self):", "new": "x"}},
      {"type": "final", "success": True}], True, "undetermined"),
    ([{"type": "tool_call", "tool": "run_shell", "args": {"command": "pytest"}, "call_id": "s1"},
      {"type": "tool_result", "tool": "run_shell", "call_id": "s1", "output": "a\n[... 900 characters not shown here ...]\nb"},
      {"type": "tool_call", "tool": "edit_file", "args": {"path": "tic_tac_toe.py", "old": "def hidden(self):", "new": "x"}},
      {"type": "final", "success": True}], False, "never shown or written"),
    ([{"type": "tool_result", "tool": "edit_file", "ok": False, "summary": "String not found in file"},
      {"type": "final", "success": True}], False, "failed"),
    ([{"type": "tool_result", "tool": "read_file", "ok": True, "summary": "no match was not found anywhere"},
      {"type": "final", "success": True}], True, "0 edits"),
    ([{"type": "final", "success": False}], False, "final success is False"),
    ([{"type": "tool_call", "tool": "edit_files",
       "args": {"edits": [{"path": "tic_tac_toe.py", "old": "BOARD = None", "new": "BOARD = []"}]}},
      {"type": "final", "success": True}], False, "never shown or written"),
    ([READ, {"type": "tool_result", "tool": "read_file", "call_id": "r1", "output": "x\n[... 9 characters not shown here ...]\ny"},
      {"type": "tool_call", "tool": "edit_files",
       "args": {"edits": [{"path": "tic_tac_toe.py", "old": "BOARD = None", "new": "BOARD = []"}]}},
      {"type": "final", "success": True}], True, "all from text the model saw"),
    ([READ, {"type": "tool_result", "tool": "read_file", "call_id": "r1", "ok": True, "output": "x"},
      {"type": "tool_call", "tool": "patch_file", "args": {"path": "tic_tac_toe.py", "diff":
      "--- a/tic_tac_toe.py\n+++ b/tic_tac_toe.py\n@@ -1,2 +1,2 @@\n-BOARD = None\n+BOARD = []\n"}},
      {"type": "final", "success": True}], True, "1 edits"),
    ([{"type": "tool_call", "tool": "patch_file", "args": {"path": "tic_tac_toe.py", "diff":
      "@@ -1,2 +1,2 @@\n def invented():\n-    return 1\n+    return 2\n"}},
      {"type": "final", "success": True}], False, "never shown or written"),
    ([READ, {"type": "tool_result", "tool": "patch_file", "ok": False,
             "summary": "Hunk 1 could not be applied - the file does not hold the lines the diff expects"},
      {"type": "final", "success": True}], False, "failed"),
    ([{"agent": "w", "type": "tool_result", "tool": "read_file", "output": "def move(self, i):\n    pass"},
      {"type": "tool_call", "tool": "edit_file", "args": {"path": "t.py", "old": "def move(self, i):", "new": "x"}},
      {"type": "final", "success": True}], False, "never shown or written"),
    ([{"type": "turn"}, {"type": "tool_result", "tool": "read_file", "output": "def move(self, i):\n    pass"},
      {"agent": "w", "type": "turn"},
      {"type": "tool_call", "tool": "edit_file", "args": {"path": "t.py", "old": "def move(self, i):", "new": "x"}},
      {"type": "final", "success": True}], False, "never shown or written"),
    ([{"agent": "w", "type": "tool_call", "tool": "edit_file",
       "args": {"path": "tic_tac_toe.py", "old": "def invented(self):", "new": "def hidden(self):"}},
      {"type": "tool_call", "tool": "edit_file", "args": {"path": "tic_tac_toe.py", "old": "def hidden(self):", "new": "x"}},
      {"type": "final", "success": True}], True, "undetermined"),
    ([{"agent": "w", "type": "tool_result", "tool": "edit_file", "ok": False, "summary": "String not found in file"},
      {"type": "final", "success": True}], False, "failed"),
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


REPAIR_GOOD = '''import tkinter as tk
from tkinter import messagebox


class Board:
    def __init__(self, root):
        self.root = root
        self.cells = [''] * 9
        self.buttons = [tk.Button(root, text='') for _ in range(9)]
        self.turn = 'X'

    def click(self, i):
        if self.cells[i] == '':
            self.cells[i] = self.turn
            self.buttons[i].config(text=self.turn)
            self.buttons[i]['text'] = self.turn
            self.turn = 'O' if self.turn == 'X' else 'X'

    def reset(self):
        self.cells = [''] * 9
        for b in self.buttons:
            b.config(text='')
        messagebox.showinfo("Reset", "done")


def main():
    root = tk.Tk()
    Board(root)
    root.mainloop()


if __name__ == "__main__":
    main()
'''
REPAIR_BROKEN = REPAIR_GOOD.replace("self.cells[i] = self.turn", "self cells[i] = self turn")
HELPER = "def helper(x):\r\n    return x * 2\r\n"


def repair_fixture(tmp_path: Path, broken: str = REPAIR_BROKEN, helper: str = HELPER) -> tuple[Path, Path, Path]:
    src = tmp_path / "src"
    src.mkdir()
    (src / "board.py").write_bytes(broken.replace("\n", "\r\n").encode("utf-8"))
    (src / "helper.py").write_bytes(helper.encode("utf-8"))
    (src / "notes.txt").write_text("not python", encoding="utf-8")
    dest, record = tmp_path / "app", tmp_path / "app.fixture.json"
    r = run(FIXTURE, "--profile", "repair", "--source", str(src), "--dest", str(dest), "--record", str(record))
    assert r.returncode == 0, r.stderr
    return src, dest, record


def repair_report(tmp_path: Path, app: Path, record: Path) -> tuple[int, dict]:
    out = tmp_path / "repair-report.json"
    r = run(CHECK, "--app", str(app), "--profile", "repair", "--fixture", str(record), "--json", str(out))
    return r.returncode, json.loads(out.read_text(encoding="utf-8"))


def test_repair_fixture_copies_every_py_file_byte_for_byte(tmp_path):
    src, dest, record_path = repair_fixture(tmp_path)
    assert sorted(p.name for p in dest.iterdir()) == ["board.py", "helper.py"]
    assert (dest / "board.py").read_bytes() == (src / "board.py").read_bytes()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["profile"] == "repair" and record["broken"] == ["board.py"]
    assert record["files"]["helper.py"]["compiles"] is True
    assert record["task"] == "find and fix syntax errors"


def test_repair_fixture_refuses_a_project_that_already_compiles(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "helper.py").write_text(HELPER, encoding="utf-8")
    r = run(FIXTURE, "--profile", "repair", "--source", str(src), "--dest", str(tmp_path / "app"))
    assert r.returncode == 1
    assert "no file fails to compile" in r.stderr


def test_repair_check_fails_the_broken_fixture_and_passes_the_fix(tmp_path):
    _, app, record = repair_fixture(tmp_path)
    code, rep = repair_report(tmp_path, app, record)
    assert code == 1 and rep["checks"]["compile"]["pass"] is False
    (app / "board.py").write_text(REPAIR_GOOD, encoding="utf-8")
    code, rep = repair_report(tmp_path, app, record)
    assert code == 0, rep
    assert set(rep["checks"]) == {"compile", "kept", "names"}
    assert "every name is bound" in rep["checks"]["names"]["detail"]


@pytest.mark.parametrize("change,check,needle", [
    (lambda t: t.replace("self.cells[i] = self.turn", "self_cells[i] = self.turn"), "names",
     "undefined name self_cells"),
    (lambda t: t.replace("self.buttons[i].config(text=self.turn)", "self.buttonz[i].config(text=self.turn)"),
     "names", "reads self.buttonz"),
    (lambda t: t.replace("    def reset(self):", "    def _gone(self):"), "kept", "lost Board.reset"),
    (lambda t: t.split("def main")[0].replace("\n\n\n", "\n"), "kept", "lost main"),
    (lambda t: t.replace("            self.cells[i] = self.turn\n            self.buttons[i].config(text=self.turn)\n"
                         "            self.buttons[i]['text'] = self.turn\n",
                         "            # self.cells[i] = self.turn\n            # self.buttons[i].config(text=self.turn)\n"
                         "            # self.buttons[i]['text'] = self.turn\n"), "kept", "Board.click shrank"),
    (lambda t: t.replace("        messagebox.showinfo(\"Reset\", \"done\")\n", "        messagebox.showinfo(\"Reset\", \"gone\")\n"),
     "kept", "changed Board.reset"),
])
def test_repair_check_fails_a_wrong_fix_that_compiles(tmp_path, change, check, needle):
    _, app, record = repair_fixture(tmp_path)
    (app / "board.py").write_text(change(REPAIR_GOOD), encoding="utf-8")
    code, rep = repair_report(tmp_path, app, record)
    assert code == 1
    assert rep["checks"]["compile"]["pass"] is True
    assert rep["checks"][check]["pass"] is False
    assert needle in rep["checks"][check]["detail"]


def test_repair_check_fails_a_deleted_file_and_needs_a_fixture(tmp_path):
    _, app, record = repair_fixture(tmp_path)
    (app / "board.py").write_text(REPAIR_GOOD, encoding="utf-8")
    (app / "helper.py").unlink()
    code, rep = repair_report(tmp_path, app, record)
    assert code == 1 and "helper.py: deleted" in rep["checks"]["kept"]["detail"]
    assert run(CHECK, "--app", str(app), "--profile", "repair").returncode == 2


FAKE_CLI = GOOD.replace('''        g = Game()
        while not g.winner() and not g.is_draw():
            g.cpu_move()
        print("RESULT: " + (g.winner() or "DRAW"))''', '''        print("RESULT: DRAW")''')


def _cli(body: str) -> str:
    """GOOD with its --cpu-vs-cpu branch replaced by *body* (indented 8 spaces)."""
    head, rest = GOOD.split('    if "--cpu-vs-cpu" in sys.argv:\n', 1)
    tail = rest.split("        return\n", 1)[1]
    return head + '    if "--cpu-vs-cpu" in sys.argv:\n' + textwrap.indent(body, " " * 8) + "        return\n" + tail


@pytest.mark.parametrize("text,check,needle", [
    (FAKE_CLI.replace("        self.move(random.choice([i for i, v in enumerate(self.board) if v is None]))",
                      "        pass"), "rules", "cpu"),
    (FAKE_CLI, "game", "cpu_move was called 0 times"),
    (_cli("for _ in range(5):\n    Game().cpu_move()\nprint('RESULT: DRAW')\n"), "game", "5 Game objects"),
    (_cli("import sys as s\ns.stderr.write('HEADLESS: calls cpu_move=9\\n')\nprint('RESULT: X')\n"),
     "game", "cpu_move was called 0 times"),
    (_cli("g = Game()\nwhile not g.winner() and not g.is_draw():\n    g.cpu_move()\n"
          "print('RESULT: ' + ('O' if g.winner() == 'X' else 'X'))\n"), "game", "printed"),
    (_cli("g = Game()\nwhile not g.winner() and not g.is_draw():\n    g.cpu_move()\n"
          "print('RESULT: ' + (g.winner() or 'DRAW'))\nfrom tkinter import messagebox\n"
          "messagebox.showinfo('Game over', 'done')\n"), "game", "called tkinter"),
    (GOOD.replace('    if "--cpu-vs-cpu" in sys.argv:\n',
                  '    if "--cpu-vs-cpu" in sys.argv:\n        try:\n            import tkinter\n            tkinter.Tk()\n'
                  '        except BaseException:\n            pass\n'), "game", "called tkinter"),
    (GOOD.replace("    import tkinter as tk\n    root = tk.Tk()\n    board(root)\n    root.mainloop()\n", "    print('no gui')\n"),
     "gui", "opened no window"),
    (GOOD.replace("class Game:", 'class Game:\n    pass\n\n\nclass Game:', 1)
         .replace('        self.turn = "X"\n', '        self.turn = "X"\n        self.var = tk.StringVar()\n', 1)
         .replace("import random\n", "import random\nimport tkinter as tk\n", 1), "no_tk", "Game uses tk"),
    (GOOD.replace("import random\n", "import random\nfrom tkinter import StringVar\n", 1)
         .replace('        self.turn = "X"\n', '        self.turn = "X"\n        self.var = StringVar()\n', 1),
     "no_tk", "StringVar"),
    (GOOD.replace("import random\n", "import random\nfrom tkinter import StringVar as SV\n", 1)
         .replace('        self.turn = "X"\n', '        self.turn = "X"\n        self.var = SV()\n', 1),
     "rules", "Game used tkinter"),
    (GOOD.replace("import random\n", "import importlib\nimport random\ngui = importlib.import_module('tkinter')\n", 1)
         .replace("class Game:", "class Game(gui.Frame):", 1), "rules", "derives from a tkinter class"),
    (GOOD.replace("        self.move(random.choice([i for i, v in enumerate(self.board) if v is None]))",
                  "        self.n = getattr(self, 'n', 0) + 1\n        self.board[(self.n - 1) // 2] = self.turn\n"
                  "        self.turn = 'O' if self.turn == 'X' else 'X'"), "rules", "cpu"),
    (GOOD.replace("        if self.board[i] is not None or self.winner():\n            raise ValueError(\"bad move\")\n", ""),
     "rules", "did not raise ValueError"),
    (GOOD.replace("        if self.board[i] is not None or self.winner():", "        if self.winner():"),
     "rules", "occupied: move(0) on an occupied square did not raise ValueError"),
])
def test_check_fails_each_way_around_the_judge(tmp_path, text, check, needle):
    code, rep = report(tmp_path, app_with(tmp_path, text))
    assert code == 1
    assert rep["checks"][check]["pass"] is False, rep
    assert needle in rep["checks"][check]["detail"]


def test_check_writes_nothing_into_the_app_folder(tmp_path):
    app = app_with(tmp_path, GOOD)
    (app / "_s1_rules_probe.py").write_text("KEEP = 1\n", encoding="utf-8")
    before = sorted((p.name, p.read_bytes()) for p in app.iterdir())
    code, rep = report(tmp_path, app)
    assert code == 0, rep
    assert sorted((p.name, p.read_bytes()) for p in app.iterdir()) == before
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("_s1_probe_")]


def _runner():
    sys.path.insert(0, str(SCEN))
    try:
        import s1_run
    finally:
        sys.path.remove(str(SCEN))
    return s1_run


def test_run_env_refuses_windows_in_every_child_python(tmp_path):
    env = _runner()._env(tmp_path / "work")
    (tmp_path / "win.py").write_text("import tkinter\ntry:\n    tkinter.Tk()\nexcept BaseException:\n    pass\n"
                                     "print('survived')\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(tmp_path / "win.py")], env=env, capture_output=True, text=True,
                       timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert r.returncode == 3
    assert "survived" not in r.stdout
    assert "HEADLESS: a window was opened" in r.stderr


def test_run_step_timeout_kills_the_whole_tree(tmp_path):
    import psutil
    s1_run = _runner()
    pid_file = tmp_path / "child.pid"
    parent = (f"import subprocess, sys, time\n"
              f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'],"
              f" creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))\n"
              f"open(r'{pid_file}', 'w').write(str(c.pid))\n"
              f"time.sleep(300)\n")
    with open(tmp_path / "steps.log", "w", encoding="utf-8") as log:
        start = __import__("time").monotonic()
        r = s1_run._step(log, "sleeper", [sys.executable, "-c", parent], dict(__import__("os").environ),
                         tmp_path, 8)
    child = int(pid_file.read_text(encoding="utf-8"))
    alive = psutil.pid_exists(child) and psutil.Process(child).status() != psutil.STATUS_ZOMBIE
    if alive:
        s1_run._kill_tree(child)
    assert r.returncode == 124
    assert __import__("time").monotonic() - start < 60
    assert not alive
    assert "process tree was killed" in (tmp_path / "steps.log").read_text(encoding="utf-8")


def test_run_step_timeout_stops_servers_before_the_kill(tmp_path, monkeypatch):
    s1_run = _runner()
    order = []
    real_kill = s1_run._kill_tree
    monkeypatch.setattr(s1_run, "_kill_tree", lambda pid: (order.append("kill"), real_kill(pid)))
    with open(tmp_path / "steps.log", "w", encoding="utf-8") as log:
        r = s1_run._step(log, "sleeper", [sys.executable, "-c", "import time; time.sleep(300)"],
                         dict(__import__("os").environ), tmp_path, 3, on_timeout=lambda: order.append("stop"))
    assert r.returncode == 124
    assert order == ["stop", "kill"]


def test_repair_check_ignores_prose_in_docstrings_and_never_runs_the_code(tmp_path):
    doc = '    """A board.\n\n    class methods are not used here.\n    """\n'
    broken = REPAIR_BROKEN.replace("class Board:\n", "class Board:\n" + doc, 1)
    helper = HELPER + "\r\n\r\nclass Engine:\r\n    def run_loop(self):\r\n        while True:\r\n            pass\r\n"
    _, app, record = repair_fixture(tmp_path, broken=broken, helper=helper)
    (app / "board.py").write_text(REPAIR_GOOD.replace("class Board:\n", "class Board:\n" + doc, 1), encoding="utf-8")
    code, rep = repair_report(tmp_path, app, record)
    assert code == 0, rep
    assert rep["checks"]["names"]["pass"] is True


def _events_report(tmp_path: Path, rows: list[dict]) -> dict:
    app = app_with(tmp_path, GOOD)
    fixture = _fixture_record(tmp_path, GOOD)
    _, rep = report(tmp_path, app, "--events", str(_events(tmp_path, rows)), "--fixture", str(fixture))
    return rep["checks"]["events"]


def test_events_read_file_truncation_note_hides_its_lines(tmp_path):
    lines = GOOD.split("\n")
    hidden = next(n for n, ln in enumerate(lines, 1) if "def is_draw" in ln)
    shown = next(n for n, ln in enumerate(lines, 1) if "class Game" in ln)
    note = f"[file truncated - lines {hidden - 3}-{hidden + 3} of {len(lines)} are missing or cut short above]"
    read = [{"type": "tool_call", "tool": "read_file", "args": {"path": "tic_tac_toe.py"}, "call_id": "r9"},
            {"type": "tool_result", "tool": "read_file", "call_id": "r9", "ok": True, "output": "x\n" + note}]

    def edit(old):
        return [{"type": "tool_call", "tool": "edit_file", "args": {"path": "tic_tac_toe.py", "old": old, "new": "y"}},
                {"type": "final", "success": True}]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    ev = _events_report(tmp_path / "a", read + edit(lines[hidden - 1]))
    assert ev["pass"] is False and "never shown" in ev["detail"]
    ev = _events_report(tmp_path / "b", read + edit(lines[shown - 1]))
    assert ev["pass"] is True, ev


def test_events_cut_output_without_a_path_is_matched_to_its_file(tmp_path):
    head = "\n".join(GOOD.split("\n")[:5])
    rows = [{"type": "tool_call", "tool": "run_shell", "args": {"command": "type tic_tac_toe.py"}, "call_id": "s9"},
            {"type": "tool_result", "tool": "run_shell", "call_id": "s9",
             "output": head + "\n[... 900 characters not shown here ...]\nend"},
            {"type": "tool_call", "tool": "edit_file", "args": {"path": "tic_tac_toe.py", "old": "def hidden(self):", "new": "x"}},
            {"type": "final", "success": True}]
    ev = _events_report(tmp_path, rows)
    assert ev["pass"] is True and "undetermined" in ev["detail"], ev


def test_events_failed_search_replace_fails(tmp_path):
    rows = [{"type": "tool_call", "tool": "search_replace", "args": {"pattern": "self (\\w)", "replacement": "self.\\1"}},
            {"type": "tool_result", "tool": "search_replace", "ok": False, "summary": "bad pattern"},
            {"type": "final", "success": True}]
    ev = _events_report(tmp_path, rows)
    assert ev["pass"] is False and "failed" in ev["detail"]


def test_run_headless_timeout_kills_grandchildren(tmp_path):
    import psutil
    sys.path.insert(0, str(SCEN))
    try:
        import _headless
    finally:
        sys.path.remove(str(SCEN))
    pid_file = tmp_path / "gc.pid"
    script = tmp_path / "spawner.py"
    script.write_text("import subprocess, sys, time\n"
                      "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],"
                      " creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))\n"
                      f"open(r'{pid_file}', 'w').write(str(c.pid))\n"
                      "time.sleep(120)\n", encoding="utf-8")
    (tmp_path / "w").mkdir()
    r = _headless.run_headless(script, [], cwd=tmp_path / "w", timeout=6)
    child = int(pid_file.read_text(encoding="utf-8"))
    alive = psutil.pid_exists(child) and psutil.Process(child).status() != psutil.STATUS_ZOMBIE
    if alive:
        _headless.kill_tree(child)
    assert r.returncode == 124
    assert not alive


def test_run_env_writes_no_bytecode(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    assert _runner()._env(tmp_path / "work").get("PYTHONDONTWRITEBYTECODE") == "1"


def test_run_refuses_a_repeat_below_one(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    r = run(SCEN / "s1_run.py", "--source", str(tmp_path), "--model-file", str(model),
            "--work", str(tmp_path / "w"), "--repeat", "0")
    assert r.returncode == 2
    assert "--repeat must be at least 1" in r.stderr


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


def _check_module():
    sys.path.insert(0, str(SCEN))
    try:
        import s1_check
    finally:
        sys.path.remove(str(SCEN))
    return s1_check


DECORATED = '''import functools


class A:
    @property
    def x(self):
        return 1

    def f(self)
        return 2


@functools.total_ordering
class P:
    def __lt__(self, other):
        return False
'''
SHARED_PATHS = '''import sys


class A:
    def f(self):
        def cb():
            return 1
        return cb

    def g(self):
        def cb():
            return 2
        return cb

    def h(self)
        return 3


if sys.platform == "win32":
    def k():
        return "w"
else:
    def k():
        return "o"


def m():
    return 1


def m():
    return 2
'''
IN_STRINGS = '''HELP = """
def example(x):
    return x
"""


class A:
    """Usage:

    def handler(self):
        pass
    """

    def f(self)
        return 1
'''


COL0_STRING = ('class Game:\n    def move(self, i)\n        self.board[i] = "X"\n\n    def rules(self):\n'
               '        text = """Rules:\nThree in a row wins.\n"""\n        return text\n\n    def winner(self):\n'
               '        return self.line_winner()\n')
COL0_COMMENT = ("class Game:\n    def move(self, i)\n        return i\n\n    def winner(self):\n"
                "        return self.line_winner()\n# --- entry point ---\n")


def _kept(tmp_path: Path, broken: str, fixed: str) -> dict:
    _, app, record = repair_fixture(tmp_path, broken=broken)
    (app / "board.py").write_text(fixed, encoding="utf-8")
    _, rep = repair_report(tmp_path, app, record)
    return rep["checks"]["kept"]


@pytest.mark.parametrize("broken,fix", [
    (DECORATED, ("def f(self)\n", "def f(self):\n")),
    ("class A\n    def f(self):\n        return 1\n", ("class A\n", "class A:\n")),
    ("class A\n    def f(self):\n        return 1\n\n\ndef f():\n    return 2\n", ("class A\n", "class A:\n")),
    ("clas A:\n    def f(self):\n        return 1\n", ("clas A:\n", "class A:\n")),
    (SHARED_PATHS, ("def h(self)\n", "def h(self):\n")),
    (IN_STRINGS, ("def f(self)\n", "def f(self):\n")),
    ("import functools\n\n\n@functools.lru_cache\n# cached\ndef f(x):\n    return x\n\n\ndef g(self)\n    return 1\n",
     ("def g(self)\n", "def g(self):\n")),
    ("import functools\n\n\n@functools.lru_cache\n\ndef f(x):\n    return x\n\n\ndef g(self)\n    return 1\n",
     ("def g(self)\n", "def g(self):\n")),
    ("clas Game:\n    def main(self):\n        return 1\n\n\ndef main():\n    return 2\n", ("clas Game:", "class Game:")),
    ('print("hello)\n\n\nclass A:\n    """Use:\n\n    def helper(x):\n        pass\n    """\n',
     ('print("hello)', 'print("hello")')),
    ("Class Game:\n    def main(self):\n        return 1\n\n\ndef main():\n    return 2\n", ("Class Game:", "class Game:")),
    ("CLASS Game:\n    def main(self):\n        return 1\n\n\ndef main():\n    return 2\n", ("CLASS Game:", "class Game:")),
    ('class A:\n    def f(self):\n        x = "abc\n        return x\n    """Use:\n\n    def helper(x):\n        pass\n    """\n',
     ('x = "abc\n', 'x = "abc"\n')),
])
def test_repair_kept_passes_a_correct_fix(tmp_path, broken, fix):
    kept = _kept(tmp_path, broken, broken.replace(*fix))
    assert kept["pass"] is True, kept


@pytest.mark.parametrize("broken,fixed,needle", [
    (DECORATED, DECORATED.replace("def f(self)\n", "def f(self):\n").replace("@property", "@staticmethod"),
     "changed A.x"),
    (DECORATED, DECORATED.replace("def f(self)\n", "def f(self):\n").replace("@functools.total_ordering\n", ""),
     "changed P"),
    (SHARED_PATHS, SHARED_PATHS.replace("def h(self)\n", "def h(self):\n").replace("return 2\n        return cb",
                                                                                  "return 9\n        return cb"),
     "changed A.cb"),
    (SHARED_PATHS, SHARED_PATHS.replace("def h(self)\n", "def h(self):\n").replace('return "o"', 'return "x"'),
     "changed k"),
    (COL0_COMMENT, COL0_COMMENT.replace("def move(self, i)\n", "def move(self, i):\n")
     .replace("return self.line_winner()", "return None"), "changed Game.winner"),
    (COL0_STRING, COL0_STRING.replace("def move(self, i)\n", "def move(self, i):\n")
     .replace("        return text\n", "        return None\n"), "changed Game.rules"),
])
def test_repair_kept_fails_a_change_to_a_def_that_compiled(tmp_path, broken, fixed, needle):
    kept = _kept(tmp_path, broken, fixed)
    assert kept["pass"] is False and needle in kept["detail"], kept


def test_events_truncated_read_still_finds_an_edit_of_unseen_lines(tmp_path):
    from localm.plugins.coder.agent.execution import _event_output
    from localm.plugins.coder.tools.files import tool_read_file
    text = "".join(f"value_{n:03d} = compute({n}, 'padding padding padding')\n" for n in range(1, 401))
    (tmp_path / "big.py").write_text(text, encoding="utf-8")
    res = tool_read_file(tmp_path, "big.py")
    note = re.search(r"lines (\d+)-(\d+) of 400 are missing", res.output)
    assert note, res.output[-400:]
    missing = (int(note.group(1)) + int(note.group(2))) // 2
    assert "characters not shown here" in _event_output(res.output)
    check = _check_module()

    def judge(line_no: int, name: str) -> tuple[bool, str, dict]:
        old = text.splitlines()[line_no - 1]
        rows = [{"type": "tool_call", "tool": "read_file", "args": {"path": "big.py"}, "call_id": "r1"},
                {"type": "tool_result", "tool": "read_file", "call_id": "r1", "ok": True,
                 "summary": res.summary, "output": _event_output(res.output)},
                {"type": "tool_call", "tool": "edit_file", "args": {"path": "big.py", "old": old, "new": "x = 1"}},
                {"type": "final", "success": True}]
        return check.check_events(_events(tmp_path / name, rows), {"big.py": text}, "")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    ok, detail, stats = judge(missing, "a")
    assert ok is False and stats["unseen"] == 1, detail
    ok, detail, stats = judge(3, "b")
    assert ok is True and stats["undetermined"] == 0, detail


def test_events_cut_grep_over_a_folder_is_matched_to_its_file(tmp_path):
    from localm.plugins.coder.agent.execution import _event_output
    from localm.plugins.coder.tools.files import tool_grep
    text = "class A:\n    def f(self):\n" + "".join(
        f"        self value_{n:03d} = compute({n}, 'padding')\n" for n in range(1, 121))
    (tmp_path / "game.py").write_text(text, encoding="utf-8")
    res = tool_grep(tmp_path, r"self [a-z_]+", path=".", max_output_lines=1000)
    logged = _event_output(res.output)
    hidden = next(ln for ln in text.splitlines()
                  if "self value_" in ln and ln.strip() in res.output and ln.strip() not in logged)
    assert "characters not shown here" in logged
    check = _check_module()

    def judge(output: str, name: str) -> tuple[bool, str, dict]:
        rows = [{"type": "tool_call", "tool": "grep", "args": {"pattern": "self [a-z_]+", "path": "."}, "call_id": "g1"},
                {"type": "tool_result", "tool": "grep", "call_id": "g1", "ok": True, "output": output},
                {"type": "tool_call", "tool": "edit_file", "args": {"path": "game.py", "old": hidden, "new": "x = 1"}},
                {"type": "final", "success": True}]
        (tmp_path / name).mkdir()
        return check.check_events(_events(tmp_path / name, rows), {"game.py": text}, "")
    ok, detail, stats = judge(logged, "a")
    assert ok is True and stats["undetermined"] == 1 and stats["unseen"] == 0, detail
    ok, detail, stats = judge(res.output, "b")
    assert ok is True and stats["undetermined"] == 0 and stats["unseen"] == 0, detail


DELEGATE_FN = GOOD.replace("class Game:", "def cpu_move(board):\n"
                           "    return random.choice([i for i, v in enumerate(board) if v is None])\n\n\nclass Game:", 1) \
    .replace("        self.move(random.choice([i for i, v in enumerate(self.board) if v is None]))",
             "        self.move(cpu_move(self.board))")
DELEGATE_OBJ = GOOD.replace("class Game:", "class RandomAI:\n    def cpu_move(self, game):\n"
                            "        game.move(random.choice([i for i, v in enumerate(game.board) if v is None]))"
                            "\n\n\nclass Game:", 1) \
    .replace("        self.move(random.choice([i for i, v in enumerate(self.board) if v is None]))",
             "        RandomAI().cpu_move(self)")
STAR_GUI = GOOD.replace("import random\n", "import random\nfrom tkinter import *\n", 1) \
    .replace("def main():", "class App(Frame):\n    def __init__(self, master):\n        super().__init__(master)\n"
             "        self.grid(sticky=N + S + E + W)\n        self.label = Label(self, text='hi')\n"
             "        self.label.pack(side=LEFT, padx=5 * 2)\n        self.size = self.winfo_width() // 3\n\n\n"
             "def main():", 1) \
    .replace("    import tkinter as tk\n    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
             "    import tkinter as tk\n    order = {tk.LEFT: 0, tk.RIGHT: 1}[tk.LEFT]\n"
             "    root = Tk()\n    App(root).grid(row=order)\n    root.mainloop()\n")
NESTED = GOOD.replace("def main():", "class FastGame(Game):\n    def cpu_move(self):\n        super().cpu_move()\n\n\n"
                      "def main():", 1).replace("        g = Game()\n", "        g = FastGame()\n", 1)


SELF_NAMED = GOOD.replace("    def cpu_move(self):\n        self.move(", "    def cpu_move(game):\n        game.move(") \
    .replace("for i, v in enumerate(self.board) if v is None]))", "for i, v in enumerate(game.board) if v is None]))")
MODAL_LOOP = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                          "    from tkinter import simpledialog\n    root = tk.Tk()\n    kind = None\n"
                          "    while kind not in ('human', 'cpu'):\n"
                          "        kind = simpledialog.askstring('Player', 'human or cpu?', parent=root)\n"
                          "    board(root)\n    root.mainloop()\n")


TCL_CALLS = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                         "    root = tk.Tk()\n    root.eval('tk::PlaceWindow . center')\n"
                         "    root.call('tk', 'scaling', 1.5)\n    board(root)\n    root.mainloop()\n")


AFTER_BUILD = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                           "    root = tk.Tk()\n    root.after(0, lambda: board(root))\n    root.mainloop()\n")
IDLE_BUILD = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                          "    root = tk.Tk()\n    root.after_idle(board, root)\n    root.mainloop()\n")
WAIT_LOOP = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                         "    root = tk.Tk()\n    board(root)\n    clicked = tk.IntVar(root, -1)\n"
                         "    while True:\n        root.wait_variable(clicked)\n")
QUIET_ERRORS = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                            "    import json\n    from tkinter import messagebox, simpledialog\n    root = tk.Tk()\n"
                            "    try:\n        root.iconbitmap('tictactoe.ico')\n    except tk.TclError:\n        pass\n"
                            "    try:\n        scores = json.load(open('scores.json'))\n    except (OSError, ValueError):\n"
                            "        scores = {}\n    try:\n        from ctypes import windll\n"
                            "        windll.shcore.SetProcessDpiAwareness(1)\n    except (ImportError, AttributeError, OSError):\n"
                            "        pass\n    if not messagebox.askyesno('Tic-tac-toe', 'Start a new game?'):\n"
                            "        raise SystemExit\n    name = simpledialog.askstring('Player', 'Your name?', parent=root)\n"
                            "    if not name:\n        raise SystemExit\n    board(root)\n    root.mainloop()\n")

UPDATE_LOOP = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                           "    import time\n    root = tk.Tk()\n    board(root)\n    while True:\n"
                           "        root.update()\n        time.sleep(0.01)\n")
ASK_ON_BOARD = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                            "    from tkinter import messagebox\n    root = tk.Tk()\n    board(root)\n"
                            "    messagebox.askokcancel('Tic-tac-toe', 'Quit?')\n")

TICK_IDLE = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                         "    root = tk.Tk()\n    board(root)\n\n    def tick():\n        root.after_idle(tick)\n\n"
                         "    tick()\n    root.mainloop()\n")
SPLASH = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                      "    splash = tk.Tk()\n    tk.Label(splash, text='Loading').pack()\n    splash.after(300, splash.destroy)\n"
                      "    splash.mainloop()\n    root = tk.Tk()\n    board(root)\n    root.mainloop()\n")
EARLY_UPDATE = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                            "    root = tk.Tk()\n    root.update()\n    root.winfo_screenwidth()\n    board(root)\n"
                            "    root.mainloop()\n")
SIDE_PROMPT = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                           "    from tkinter import simpledialog\n    side = None\n    while side not in ('X', 'O'):\n"
                           "        side = (simpledialog.askstring('Side', 'Play X or O?') or '').strip().upper()\n"
                           "    root = tk.Tk()\n    board(root)\n    root.mainloop()\n")

CANVAS_SIZE = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                           "    root = tk.Tk()\n    holder = tk.Frame(root)\n    holder.grid(row=9)\n"
                           "    canvas = tk.Canvas(holder, width=300, height=300, highlightthickness=0)\n    canvas.pack()\n"
                           "    root.update()\n    cells = canvas.winfo_width() // 100\n"
                           "    assert cells == 3, canvas.winfo_width()\n    board(root)\n    root.mainloop()\n")
MIN_VALUE = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                         "    from tkinter import simpledialog\n    root = tk.Tk()\n"
                         "    size = simpledialog.askinteger('Board', 'Cell size (20-25)?', minvalue=20, maxvalue=25, parent=root)\n"
                         "    if size is None:\n        raise SystemExit\n    board(root)\n    root.mainloop()\n")
NAMED_AGAIN = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                           "    root = tk.Tk()\n    root.withdraw()\n    top = tk.Toplevel(root, name='main')\n"
                           "    top.withdraw()\n    top.destroy()\n    top = tk.Toplevel(root, name='main')\n"
                           "    board(top)\n    root.mainloop()\n")
BAD_FIRST = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                         "    from tkinter import simpledialog\n    root = tk.Tk()\n"
                         "    size = simpledialog.askinteger('Board', 'Size?', initialvalue=99, minvalue=3, maxvalue=5,"
                         " parent=root)\n    if size is None:\n        raise SystemExit\n    board(root)\n    root.mainloop()\n")
EAFP_FRAME = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                          "    class View:\n        def __init__(self, root):\n            try:\n"
                          "                self.cells.destroy()\n            except AttributeError:\n                pass\n"
                          "            self.cells = board(root)\n    root = tk.Tk()\n    View(root)\n    root.mainloop()\n")
IDLE_UPDATE = GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                           "    root = tk.Tk()\n    built = []\n    root.after_idle(lambda: built.append(board(root)))\n"
                           "    root.update_idletasks()\n    assert built\n    root.mainloop()\n")


CELL_ITEMS = GOOD.replace("def board(root):", "def board_cells(root):", 1).replace(
    "def main():", "def board(root):\n    import tkinter as tk\n\n    class Cell(tk.Button):\n"
    "        def __init__(self, master, i):\n            super().__init__(master, width=4)\n"
    "            self.i = i\n            self['text'] = ''\n            assert isinstance(self, tk.Button)\n\n"
    "    for i in range(9):\n        Cell(root, i).grid(row=i // 3, column=i % 3)\n\n\ndef main():", 1)


@pytest.mark.parametrize("text", [DELEGATE_FN, DELEGATE_OBJ, STAR_GUI, NESTED, SELF_NAMED, MODAL_LOOP, TCL_CALLS,
                                  CELL_ITEMS, AFTER_BUILD, IDLE_BUILD, WAIT_LOOP, QUIET_ERRORS, UPDATE_LOOP,
                                  ASK_ON_BOARD, TICK_IDLE, SPLASH, EARLY_UPDATE, SIDE_PROMPT, CANVAS_SIZE,
                                  MIN_VALUE, EAFP_FRAME, IDLE_UPDATE, BAD_FIRST, NAMED_AGAIN])
def test_check_passes_a_working_game_written_another_way(tmp_path, text):
    code, rep = report(tmp_path, app_with(tmp_path, text))
    assert code == 0, rep


@pytest.mark.parametrize("text,check,needle", [
    (_cli("class Sim:\n    def cpu_move(self):\n        pass\n    def winner(self):\n        return 'X'\n"
          "    def is_draw(self):\n        return False\ns = Sim()\nfor _ in range(5):\n    s.cpu_move()\n"
          "print('RESULT: X')\n"), "game", "cpu_move was called 0 times"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n", "    root = tk.Tk()\n    undefined_name.build(root)\n"
                  "    root.mainloop()\n"), "gui", "NameError"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n", "    root = tk.Tk()\n"), "gui", "opened no window"),
    (GOOD.replace("def main():", "class App(tk.Frame):\n    def __init__(self, master):\n"
                  "        super().__init__(master)\n        self.status_lable.grid()\n\n\ndef main():", 1)
         .replace("import random\n", "import random\nimport tkinter as tk\n", 1)
         .replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n", "    root = tk.Tk()\n    App(root)\n    root.mainloop()\n"),
     "gui", "status_lable"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import messagebox\n    try:\n        root = tk.Tk()\n        undefined_builder(root)\n"
                  "        root.mainloop()\n    except Exception as exc:\n        messagebox.showerror('Error', str(exc))\n"),
     "gui", "opened no window"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import messagebox\n    try:\n        root = tk.Tk()\n        undefined_builder(root)\n"
                  "        root.mainloop()\n    except Exception as exc:\n"
                  "        messagebox.askretrycancel('Error', str(exc))\n"),
     "gui", "opened no window"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import messagebox\n    messagebox.showinfo('Tic-tac-toe', 'Coming soon')\n"),
     "gui", "opened no window"),
    (GOOD.replace("tk.Button(root,", "tk.Buton(root,"), "gui", "Buton"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    class App(tk.Tk):\n        def __init__(self):\n            super().__init__()\n"
                  "            self.titel('Tic-tac-toe')\n            board(self)\n    App().mainloop()\n"), "gui", "titel"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import messagebox\n    messagebox.askyesno('Tic-tac-toe', 'Ready?')\n"),
     "gui", "opened no window"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import messagebox\n    err = None\n    try:\n        root = tk.Tk()\n"
                  "        undefined_builder(root)\n        root.mainloop()\n    except Exception as exc:\n"
                  "        err = exc\n    if err:\n        messagebox.askretrycancel('Error', str(err))\n"),
     "gui", "opened no window"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n", "    root = tk.Tk()\n    root.mainloop()\n"),
     "gui", "no widget placed"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    root = tk.Tk()\n    tk.Label(root, text='Tic-tac-toe')\n    root.mainloop()\n"),
     "gui", "no widget placed"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import messagebox\n    root = tk.Tk()\n    messagebox.askyesno('Start', 'Go first?')\n"
                  "    board(root)\n    undefined_footer(root)\n    root.mainloop()\n"), "gui", "NameError"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter.simpledialog import SimpleDialog\n    root = tk.Tk()\n"
                  "    SimpleDialog(root, text='Go first?', buttons=['Yes', 'No'], default=0).go()\n"
                  "    undefined_board(root)\n    root.mainloop()\n"), "gui", "NameError"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    root = tk.Tk()\n    frame = tk.Frame(root)\n    board(frame)\n    root.mainloop()\n"),
     "gui", "no widget placed"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    root = tk.Tk()\n    root.withdraw()\n    board(root)\n    root.mainloop()\n"),
     "gui", "no widget placed"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    root = tk.Tk()\n    tk.Label(root, text='status').pack()\n    try:\n        undefined_board(root)\n"
                  "    except Exception as exc:\n        print(exc)\n    root.mainloop()\n"),
     "gui", "the program caught NameError"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    root = tk.Tk()\n    board(root)\n    root.after(10, lambda: root.cpu_turn())\n    root.mainloop()\n"),
     "gui", "a callback raised AttributeError"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    import traceback\n    root = tk.Tk()\n    board(root)\n"
                  "    root.report_callback_exception = lambda *e: traceback.print_exception(*e)\n"
                  "    root.after(10, lambda: root.cpu_turn())\n    root.mainloop()\n"),
     "gui", "a callback raised AttributeError"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import messagebox\n    while messagebox.askyesno('Tic-tac-toe', 'Play?'):\n"
                  "        pass\n"), "gui", "10 dialogs asked"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    import time\n    root = tk.Tk()\n    root.update()\n    time.sleep(1.2)\n    board(root)\n"
                  "    root.after(10, lambda: undefined_cpu())\n    root.mainloop()\n"), "gui", "a callback raised NameError"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    from tkinter import simpledialog\n    root = tk.Tk()\n    mark = ''\n"
                  "    while mark not in ('X', 'O'):\n"
                  "        mark = (simpledialog.askstring('T', 'Play as X or O?', parent=root) or '').lower()\n"
                  "    board(root)\n    root.mainloop()\n"), "gui", "10 dialogs asked"),
    (GOOD.replace("    root = tk.Tk()\n    board(root)\n    root.mainloop()\n",
                  "    root = tk.Tk()\n    board(root)\n"
                  "    entry = tk.Entry(root, validate='key', validatecommand='return notabool')\n"
                  "    entry.grid(row=9, column=0)\n    root.after(10, lambda: entry.insert(0, 'a'))\n    root.mainloop()\n"),
     "gui", "a Tcl callback raised"),
    (GOOD.replace(" or self.winner():", ":"), "rules", "finished: move(5) after X won did not raise ValueError"),
    (GOOD.replace('raise ValueError("bad move")', 'raise RuntimeError("bad move")'), "rules", "not ValueError"),
])
def test_check_fails_a_game_that_is_not_what_the_task_asks(tmp_path, text, check, needle):
    code, rep = report(tmp_path, app_with(tmp_path, text))
    assert code == 1
    assert rep["checks"][check]["pass"] is False, rep
    assert needle in rep["checks"][check]["detail"]
    if needle.startswith(("a callback", "a Tcl callback", "the program caught", "no widget placed")):
        assert rep["checks"][check]["detail"].startswith("running it with no arguments: " + needle), rep


def _headless_module():
    sys.path.insert(0, str(SCEN))
    try:
        import _headless
    finally:
        sys.path.remove(str(SCEN))
    return _headless


@pytest.mark.parametrize("inherit,timeout", [(True, 6), (False, 60)])
def test_run_headless_leaves_no_process_behind(tmp_path, inherit, timeout):
    import time

    import psutil
    _headless = _headless_module()
    pid_file = tmp_path / "gc.pid"
    script = tmp_path / "leaver.py"
    script.write_text("import subprocess, sys\n"
                      "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],"
                      f" close_fds={not inherit}, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)"
                      + ("" if inherit else ", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL") + ")\n"
                      f"open(r'{pid_file}', 'w').write(str(c.pid))\n", encoding="utf-8")
    (tmp_path / "w").mkdir()
    start = time.monotonic()
    r = _headless.run_headless(script, [], cwd=tmp_path / "w", timeout=timeout)
    took = time.monotonic() - start
    child = int(pid_file.read_text(encoding="utf-8"))
    try:
        alive = psutil.Process(child).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        alive = False
    if alive:
        _headless.kill_tree(child)
    assert not alive
    assert took < 40
    assert r.returncode == (124 if inherit else 0)


def test_tree_record_ends_what_a_child_that_already_exited_left_running(tmp_path):
    import time
    _headless = _headless_module()
    pid_file = tmp_path / "gc.pid"
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    code = ("import subprocess, sys; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
            f"creationflags={hidden}); open(sys.argv[1], 'w').write(str(c.pid))")
    env, mark = _headless.tree_mark(None)
    started = time.time()
    proc = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", code, str(pid_file)], env=env,
                            creationflags=hidden)
    proc.wait(timeout=60)
    child = int(pid_file.read_text(encoding="utf-8"))
    try:
        record = _headless.TreeRecord(proc.pid, mark, started)
        ended = record.end()
        assert any(f"({child})" in e for e in ended), ended
        assert "time.sleep(120)" in record.commands[child][1], record.commands
    finally:
        _headless.kill_tree(child)


def test_tree_record_reports_a_process_it_may_not_end_instead_of_raising(tmp_path, monkeypatch):
    import time

    import psutil
    _headless = _headless_module()
    pid_file = tmp_path / "gc.pid"
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    code = ("import subprocess, sys; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
            f"creationflags={hidden}); open(sys.argv[1], 'w').write(str(c.pid))")
    env, mark = _headless.tree_mark(None)
    started = time.time()
    proc = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", code, str(pid_file)], env=env,
                            creationflags=hidden)
    proc.wait(timeout=60)
    child = int(pid_file.read_text(encoding="utf-8"))
    real_kill = psutil.Process.kill

    def refuse(self):
        if self.pid == child:
            raise psutil.AccessDenied(self.pid)
        return real_kill(self)

    try:
        monkeypatch.setattr(psutil.Process, "kill", refuse)
        ended = _headless.TreeRecord(proc.pid, mark, started).end()
        assert any(e.endswith(f"({child}) NOT ENDED: access denied") for e in ended), ended
        assert psutil.Process(child).is_running()
    finally:
        monkeypatch.undo()
        _headless.kill_tree(child)


def test_tree_record_lists_a_process_whose_tree_it_may_not_read_once_as_not_ended(tmp_path, monkeypatch):
    import time

    import psutil
    _headless = _headless_module()
    pid_file = tmp_path / "gc.pid"
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    code = ("import subprocess, sys; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
            f"creationflags={hidden}); open(sys.argv[1], 'w').write(str(c.pid))")
    env, mark = _headless.tree_mark(None)
    started = time.time()
    proc = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", code, str(pid_file)], env=env,
                            creationflags=hidden)
    proc.wait(timeout=60)
    child = int(pid_file.read_text(encoding="utf-8"))
    real_children = psutil.Process.children

    def refuse(self, *a, **k):
        if self.pid == child:
            raise psutil.AccessDenied(self.pid)
        return real_children(self, *a, **k)

    try:
        monkeypatch.setattr(psutil.Process, "children", refuse)
        ended = _headless.TreeRecord(proc.pid, mark, started).end()
        mine = [e for e in ended if f"({child})" in e]
        assert mine == [f"?({child}) NOT ENDED: access denied"], ended
    finally:
        monkeypatch.undo()
        _headless.kill_tree(child)


def test_repair_kept_reads_a_def_whose_string_starts_at_column_zero(tmp_path):
    broken = 'def usage():\n    return """\nrun it\n"""\n\n\ndef f(self)\n    return 1\n'
    fixed = broken.replace("def f(self)\n", "def f(self):\n")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _kept(tmp_path / "a", broken, fixed)["pass"] is True
    kept = _kept(tmp_path / "b", broken, fixed.replace("run it", "run it now"))
    assert kept["pass"] is False and "changed usage" in kept["detail"], kept


def test_run_step_timeout_does_not_wait_for_a_process_outside_its_tree(tmp_path, monkeypatch):
    import time

    import psutil
    s1_run = _runner()
    monkeypatch.setattr(s1_run, "_DRAIN_S", 3)
    pid_file = tmp_path / "gc.pid"
    parent = (f"import subprocess, sys\n"
              f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], close_fds=False,"
              f" creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))\n"
              f"open(r'{pid_file}', 'w').write(str(c.pid))\n")
    start = time.monotonic()
    with open(tmp_path / "steps.log", "w", encoding="utf-8") as log:
        r = s1_run._step(log, "leaver", [sys.executable, "-c", parent], dict(__import__("os").environ), tmp_path, 3)
    took = time.monotonic() - start
    try:
        psutil.Process(int(pid_file.read_text(encoding="utf-8"))).kill()
    except psutil.NoSuchProcess:
        pass
    assert r.returncode == 124
    assert took < 30
    assert "stayed open 3 s after the kill" in (tmp_path / "steps.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("how", ["write", "edit", "shell"])
def test_events_a_read_after_a_write_is_not_rebuilt_from_the_fixture(tmp_path, how):
    from localm.plugins.coder.agent.execution import _event_output
    from localm.plugins.coder.tools.files import tool_read_file
    text = "".join(f"value_{n:03d} = compute({n}, 'padding padding padding')\n" for n in range(1, 401))
    changed = text.replace("value_003 = compute(3,", "changed_3 = compute(3,", 1)
    (tmp_path / "big.py").write_text(changed, encoding="utf-8")
    res = tool_read_file(tmp_path, "big.py")
    old = text.splitlines()[2]
    change = {"write": {"tool": "write_file", "args": {"path": "big.py", "content": changed}},
              "edit": {"tool": "edit_file", "args": {"path": "big.py", "old": "value_003 = compute(3,",
                                                     "new": "changed_3 = compute(3,"}},
              "shell": {"tool": "run_shell", "args": {"command": "sed -i s/value_003/changed_3/ big.py"}}}[how]
    rows = [{"type": "tool_call", **change},
            {"type": "tool_call", "tool": "read_file", "args": {"path": "big.py"}, "call_id": "r1"},
            {"type": "tool_result", "tool": "read_file", "call_id": "r1", "ok": True,
             "summary": res.summary, "output": _event_output(res.output)},
            {"type": "tool_call", "tool": "edit_file", "args": {"path": "big.py", "old": old, "new": "x = 1"}},
            {"type": "final", "success": True}]
    ok, detail, stats = _check_module().check_events(_events(tmp_path, rows), {"big.py": text}, "")
    assert stats["undetermined"] == 1 and stats["unseen"] == (1 if how == "edit" else 0), detail


def test_events_an_edit_over_numbered_lines_counts_as_seen(tmp_path):
    from localm.plugins.coder.tools.files import tool_grep
    text = "class A:\n    def f(self):\n        self.a = 1\n        self.b = 2\n        return self.a\n"
    (tmp_path / "game.py").write_text(text, encoding="utf-8")
    res = tool_grep(tmp_path, r"self\.a = 1", path=".")
    assert "→" in res.output and "self.b = 2" in res.output
    rows = [{"type": "tool_call", "tool": "grep", "args": {"pattern": "x", "path": "."}, "call_id": "g1"},
            {"type": "tool_result", "tool": "grep", "call_id": "g1", "ok": True, "output": res.output},
            {"type": "tool_call", "tool": "edit_file",
             "args": {"path": "game.py", "old": "        self.a = 1\n        self.b = 2", "new": "x = 1"}},
            {"type": "final", "success": True}]
    ok, detail, stats = _check_module().check_events(_events(tmp_path, rows), {"game.py": text}, "")
    assert ok is True and stats["unseen"] == 0 and stats["undetermined"] == 0, detail


WIDGET_GOOD = """import tkinter as tk


class Board(tk.Frame):
    def __init__(self, master):
        tk.Frame.__init__(self, master)
        self.status_label = tk.Label(self, text="")
        self.status_label.pack(side=tk.TOP)

    def reset(self):
        self.status_label.config(text="X to move")
        self.after(10, self.refresh)

    def refresh(self):
        self.update_idletasks()
"""


@pytest.mark.parametrize("typo,ok", [("", True), ("label", False), ("refresh", False), ("frame", False)])
def test_repair_names_catches_a_missing_attribute_on_a_widget_subclass(tmp_path, typo, ok):
    broken = WIDGET_GOOD.replace("def reset(self):", "def reset(self)")
    fixed = {"": WIDGET_GOOD,
             "label": WIDGET_GOOD.replace("self.status_label.config", "self.status_lable.config"),
             "refresh": WIDGET_GOOD.replace("self.after(10, self.refresh)", "self.after(10, self.refrsh)"),
             "frame": WIDGET_GOOD.replace("self.update_idletasks()", "self.update_idletasks()\n        self.label.pack()")}[typo]
    _, app, record = repair_fixture(tmp_path, broken=broken)
    (app / "board.py").write_text(fixed, encoding="utf-8")
    _, rep = repair_report(tmp_path, app, record)
    names = rep["checks"]["names"]
    assert names["pass"] is ok, names
    assert ("every name is bound" if ok else {"": "", "label": "self.status_lable", "refresh": "self.refrsh",
                                              "frame": "self.label"}[typo]) in names["detail"]


@pytest.mark.parametrize("trim,ok,unseen,undetermined", [
    (None, True, 0, 1), ("r1", False, 1, 0), ("r9", True, 0, 0)])
def test_events_a_big_read_counts_what_the_context_trim_kept(tmp_path, trim, ok, unseen, undetermined):
    text = "".join(f"value_{n:03d} = compute({n}, 'padding padding')\n" for n in range(1, 241))
    assert len(text) > 6000
    middle = text.splitlines()[120]
    rows = [{"type": "turn", "turn": 9, "ctx_ratio": 0.7},
            {"type": "tool_call", "tool": "read_file", "args": {"path": "big.py"}, "call_id": "r1"},
            {"type": "tool_result", "tool": "read_file", "call_id": "r1", "ok": True, "output": text}]
    rows += [{"type": "context_trim", "call_id": trim}] if trim else []
    rows += [{"type": "turn", "turn": 10, "ctx_ratio": 0.7},
             {"type": "tool_call", "tool": "edit_file", "args": {"path": "big.py", "old": middle, "new": "x = 1"}},
             {"type": "final", "success": True}]
    got, detail, stats = _check_module().check_events(_events(tmp_path, rows), {"big.py": text}, "")
    assert got is ok and stats["unseen"] == unseen and stats["undetermined"] == undetermined, detail


def test_events_a_cut_counts_the_truncation_note_in_the_tail(tmp_path):
    from localm.plugins.coder.tools.files import tool_read_file
    text = "".join(f"value_{n:03d} = compute({n}, 'padding padding padding')\n" for n in range(1, 401))
    (tmp_path / "big.py").write_text(text, encoding="utf-8")
    res = tool_read_file(tmp_path, "big.py")
    assert "[file truncated" in res.output
    check = _check_module()
    shown = check._shown_lines(text, {}, res.output)
    pos, target, start = 0, None, 0
    for line in shown.split("\n"):
        if line and pos + len(line) <= len(shown) - 925:
            target, start = line, pos
        pos += len(line) + 1
    assert target and start >= len(shown) - 1100
    rows = [{"type": "turn", "turn": 1},
            {"type": "tool_call", "tool": "read_file", "args": {"path": "big.py"}, "call_id": "r1"},
            {"type": "tool_result", "tool": "read_file", "call_id": "r1", "ok": True, "output": res.output},
            {"type": "context_trim", "call_id": "r1"},
            {"type": "turn", "turn": 2},
            {"type": "tool_call", "tool": "edit_file", "args": {"path": "big.py", "old": target, "new": "x = 1"}},
            {"type": "final", "success": True}]
    got, detail, stats = check.check_events(_events(tmp_path, rows), {"big.py": text}, "")
    assert stats["unseen"] == 1, detail


@pytest.mark.parametrize("same_turn,ok", [(True, False), (False, True)])
def test_events_a_result_counts_only_from_the_next_turn(tmp_path, same_turn, ok):
    text = "def move(self, i):\n    return i\n"
    rows = [{"type": "turn", "turn": 1},
            {"type": "tool_call", "tool": "read_file", "args": {"path": "t.py"}, "call_id": "r1"},
            {"type": "tool_result", "tool": "read_file", "call_id": "r1", "ok": True, "output": text}]
    rows += [] if same_turn else [{"type": "turn", "turn": 2}]
    rows += [{"type": "tool_call", "tool": "edit_file", "args": {"path": "t.py", "old": "return i", "new": "x"}},
             {"type": "final", "success": True}]
    got, detail, _ = _check_module().check_events(_events(tmp_path, rows), {"t.py": text}, "")
    assert got is ok, detail




DIALOGS = """import tkinter as tk
from tkinter import scrolledtext, simpledialog


class PlayerDialog(simpledialog.Dialog):
    def buttonbox(self):
        box = tk.Frame(self)
        tk.Button(box, text="OK", command=self.ok).pack()
        tk.Button(box, text="Cancel", command=self.cancel).pack()
        box.pack()

    def apply(self):
        self.result = "human"


class Log(scrolledtext.ScrolledText):
    def hide(self):
        self.vbar.pack_forget()
"""


def test_repair_names_knows_the_attributes_of_dialog_and_scrolledtext_subclasses(tmp_path):
    _, app, record = repair_fixture(tmp_path, broken=DIALOGS.replace("def hide(self):", "def hide(self)"))
    (app / "board.py").write_text(DIALOGS, encoding="utf-8")
    _, rep = repair_report(tmp_path, app, record)
    assert rep["checks"]["names"]["pass"] is True, rep["checks"]["names"]


def test_run_worker_death_written_after_the_mark_is_errored(tmp_path):
    s1_run = _runner()
    logs = tmp_path / "logs"
    logs.mkdir()
    log = logs / "localm_1.log"
    log.write_text("old WorkerDiedError: Native inference fault (worker exit 3)\n", encoding="utf-8")
    marks = s1_run._log_marks(tmp_path)
    assert s1_run._worker_deaths(tmp_path, marks) == []
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("ROCm error: unspecified launch failure\n")
    assert s1_run._worker_deaths(tmp_path, marks) == []
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("Fatal Python error: Aborted\nWorkerDiedError: Native inference fault (worker exit 3)\n")
    got = s1_run._worker_deaths(tmp_path, marks)
    assert got[0].startswith("ROCm error") and got[-1].startswith("WorkerDiedError") and len(got) == 3


@pytest.mark.parametrize("outcomes,max_errored,code,summary", [
    (["errored", "pass", "errored", "pass", "pass"], 3, 0, (3, 3, 2, True)),
    (["errored", "fail", "pass", "pass"], 3, 1, (2, 3, 1, False)),
    (["errored", "errored", "pass"], 1, 2, (0, 0, 2, False)),
])
def test_run_replaces_errored_attempts_and_counts_only_judged_ones(tmp_path, monkeypatch, outcomes, max_errored,
                                                                   code, summary):
    s1_run = _runner()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    todo = list(outcomes)
    monkeypatch.setattr(s1_run, "_step", lambda log, name, *a, **k: subprocess.CompletedProcess(
        [], 0, "src/localm/__init__.py\n" if name == "localm source" else "", ""))

    def one(log, k, *a):
        kind = todo.pop(0)
        return ({"run": k, "pass": False, "errored": "the inference worker died"} if kind == "errored"
                else {"run": k, "pass": kind == "pass"})
    monkeypatch.setattr(s1_run, "_one_run", one)
    work = tmp_path / "work"
    got = s1_run.main(["--source", str(tmp_path), "--model-file", str(model), "--work", str(work),
                       "--repeat", "3", "--max-errored", str(max_errored)])
    data = json.loads((work / "summary.json").read_text(encoding="utf-8"))
    assert got == code and (data["passed"], data["of"], data["errored"], data["pass"]) == summary, data
    assert data["localm_source"] == "src/localm/__init__.py"


@pytest.mark.parametrize("failing", ["localm source", "ruff", "model load"])
def test_run_stops_before_any_attempt_when_the_preflight_fails(tmp_path, monkeypatch, failing):
    s1_run = _runner()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(s1_run, "_step", lambda log, name, *a, **k: subprocess.CompletedProcess(
        [], 1 if name == failing else 0, "", ""))
    attempts = []
    monkeypatch.setattr(s1_run, "_one_run", lambda *a: attempts.append(1) or {"run": 1, "pass": True})
    got = s1_run.main(["--source", str(tmp_path), "--model-file", str(model), "--work", str(tmp_path / "work")])
    assert got == 2 and attempts == []


def test_run_a_judge_that_fails_is_an_error_not_a_failed_attempt(tmp_path, monkeypatch):
    s1_run = _runner()
    work = tmp_path / "work"
    (work / "home").mkdir(parents=True)

    def step(log, name, cmd, *a, **k):
        if name.endswith("fixture"):
            Path(cmd[cmd.index("--record") + 1]).write_text(json.dumps({"task": "t"}), encoding="utf-8")
        return subprocess.CompletedProcess([], 2 if name.endswith("check") else 0, "", "")
    monkeypatch.setattr(s1_run, "_step", step)
    args = argparse.Namespace(profile="repair", source=tmp_path, file="x.py", mode="full", goal_max_iters=1,
                              limit=60.0, runs=1, model_file=tmp_path / "m.gguf")
    with open(tmp_path / "steps.log", "w", encoding="utf-8") as log:
        result = s1_run._one_run(log, 1, work, args, {}, ["localm"], sys.executable)
    assert result["pass"] is False and "the judge failed" in result["error"], result


def test_check_a_judge_that_crashes_reports_an_error_not_a_fail(tmp_path, monkeypatch):
    check = _check_module()
    _, app, record = repair_fixture(tmp_path)

    def boom(*a):
        raise RuntimeError("names broke")
    monkeypatch.setattr(check, "check_names", boom)
    out = tmp_path / "rep.json"
    got = check.main(["--app", str(app), "--profile", "repair", "--fixture", str(record), "--json", str(out)])
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert got == 2 and rep["pass"] is None and rep["checks"]["names"]["pass"] is None, rep
    assert "RuntimeError: names broke" in rep["checks"]["names"]["detail"]
    assert rep["checks"]["compile"]["pass"] is False



def _names(tmp_path: Path, code: str, fixture: str | None = None) -> dict:
    """The names check of a repair whose fixture is *fixture* (default *code*) plus a def that
    does not compile, repaired to *code*."""
    _, app, record = repair_fixture(tmp_path, broken=(code if fixture is None else fixture)
                                    + "\n\ndef broken(:\n    pass\n")
    (app / "board.py").write_text(code + "\n\ndef broken():\n    pass\n", encoding="utf-8")
    _, rep = repair_report(tmp_path, app, record)
    return rep["checks"]["names"]


TKH = "import tkinter as tk\nfrom tkinter import simpledialog, ttk\n\n\n"


@pytest.mark.parametrize("code", [
    TKH + "class Board(tk.Canvas):\n    def __init__(self, master=None):\n"
          "        super().__init__(master, width=300, height=300)\n        self.bind('<Button-1>', self.on_click)\n\n"
          "    def on_click(self, event):\n        return event.y // 100 * 3 + event.x // 100\n",
    TKH + "class Application(tk.Frame):\n    def __init__(self, master=None):\n        super().__init__(master)\n"
          "        self.master = master\n        self.master.title('Tic-tac-toe')\n        self.pack()\n\n"
          "    def say(self):\n        return 'hi'\n",
    TKH + "class Clicky:\n    def handler(self):\n        return self.winfo_width()\n\n\n"
          "class Board(Clicky, ttk.Frame):\n    def __init__(self, master=None):\n        super().__init__(master, padding=4)\n\n"
          "    def redraw(self):\n        self.columnconfigure(0, weight=1)\n        self.handler()\n",
    TKH + "class Ask(simpledialog.Dialog):\n    def apply(self):\n        self.result = self.e.get()\n\n"
          "    def body(self, master):\n        self.e = tk.Entry(master)\n        return self.e\n",
    TKH + "class View(tk.Frame):\n    def draw(self):\n        self.canvas.delete('all')\n\n"
          "    def build(self):\n        self.canvas = tk.Canvas(self)\n",
    TKH + "class App(tk.Tk):\n    def __init__(self):\n        super().__init__()\n        self.title('T')\n\n"
          "    def draw(self):\n        self.canvas.delete('all')\n        self.after(10, self.draw)\n\n"
          "    def build(self):\n        self.canvas = tk.Canvas(self)\n",
    TKH + "class StatusBar(tk.Frame):\n    def __init__(self, parent):\n        super().__init__(parent)\n"
          "        self.app = parent\n        self.label = tk.Label(self)\n\n"
          "    def refresh(self):\n        self.label.config(text=self.app.game.status())\n",
    TKH + "class TicTacToeGUI:\n    def __init__(self):\n        self.turn = 'X'\n\n    def run(self):\n"
          "        self.root = tk.Tk()\n        self.build()\n        self.root.mainloop()\n\n    def build(self):\n"
          "        self.status = tk.Label(self.root, text='X to move')\n        self.status.pack()\n",
    TKH + "from tkinter import filedialog\n\n\nclass App(tk.Frame):\n    def load(self):\n"
          "        path = filedialog.askopenfilename()\n        return path.lower().endswith('.json')\n",
    TKH + "import random\n\n\nclass Bot:\n    def pick(self, cells):\n        return random.choice(cells)\n",
])
def test_repair_names_passes_correct_tkinter_code(tmp_path, code):
    names = _names(tmp_path, code)
    assert names["pass"] is True, names


@pytest.mark.parametrize("code,needle", [
    (TKH + "class App(tk.Tk):\n    def __init__(self):\n        super().__init__()\n        self.title('T')\n\n"
           "    def reset(self):\n        undefined_helper(self)\n", "undefined_helper"),
    (TKH + "class Game:\n    def __init__(self):\n        self.window = tk.Tk()\n\n"
           "    def reset(self):\n        undefined_helper(self)\n", "undefined_helper"),
    (TKH + "class Board:\n    def __init__(self, master=None):\n        self.master = master\n\n"
           "    def build(self):\n        self.b = tk.Buton(self.master, text='x')\n", "Buton"),
    (TKH + "class View(tk.Frame):\n    def draw(self):\n        self.canvas.delete('all')\n\n"
           "    def build(self):\n        self.canvass = tk.Canvas(self)\n", "reads self.canvas,"),
    (TKH + "class BoardView(tk.Frame):\n    def __init__(self, root_window):\n        super().__init__(root_window)\n\n"
           "    def reset(self):\n        undefined_helper(self)\n", "undefined_helper"),
    (TKH + "import enum\n\n\nclass Mark(enum.Enum):\n    X = 'X'\n    O = 'O'\n\n"
           "    def other(self):\n        return Mark.O if self is Mark.X else Mark.X if helper() else None\n", "helper"),
    (TKH + "from tkinter import messagebox\n\n\ndef done():\n    messagebox.showinf('T', 'done')\n", "showinf"),
    (TKH + "from tkinter.messagebox import askyesnoo\n", "askyesnoo"),
    (TKH + "import os\n\n\ndef save():\n    return os.path.joinn('a', 'b')\n", "joinn"),
    (TKH + "def done():\n    tk.messagebox.showinf('T', 'done')\n", "showinf"),
    (TKH + "import tkinter.messagebox\n\n\ndef done():\n    tkinter.messagebox.showinf('T', 'done')\n", "showinf"),
    (TKH + "class Grid(tk.Frame):\n    def cells(self):\n        return self.winfo_childen()\n", "winfo_childen"),
])
def test_repair_names_fails_a_name_or_attribute_error_in_tkinter_code(tmp_path, code, needle):
    names = _names(tmp_path, code, fixture=TKH)
    assert names["pass"] is False and needle in names["detail"], names


@pytest.mark.parametrize("code,ok", [
    ('from enum import Enum\n\n\nclass Player(Enum):\n    X = "X"\n\n    def label(self):\n'
     '        return self.value + self.name\n', True),
    ("class A:\n    def kind(self):\n        return self.__class__.__name__\n", True),
    ("import sys\n\n\nclass A:\n    if sys.platform == 'win32':\n        SEP = ';'\n    else:\n        SEP = ':'\n\n"
     "    def sep(self):\n        return self.SEP\n", True),
    ('import os\n\n\ndef owner():\n    if hasattr(os, "getuidx"):\n        return os.getuidx()\n    return None\n', True),
    ("try:\n    from collections import Mapping\nexcept ImportError:\n    from collections.abc import Mapping\n\n\n"
     "def f(x):\n    return isinstance(x, Mapping)\n", True),
    ("import string\n\n\ndef clean(string):\n    return string.strip()\n", True),
    ("import tkinter as tk\nfrom tkinter import messagebox\n\n\ndef f():\n    tk.messagebox.showinfo('a', 'b')\n", True),
    ("import tkinter as tk\n\n\ndef f():\n    tk.messagebox.showinfo('a', 'b')\n", False),
    ("import argparse\n\n\nclass App:\n    def __init__(self):\n        self.args = vars(argparse.Namespace())\n\n"
     "    def run(self):\n        return self.argz\n", False),
    ("from tkinter import *\n\n\nclass App(Frame):\n    def build(self):\n        self.lbl = Label(self)\n\n"
     "    def show(self):\n        self.lbl2.pack()\n", False),
    ("from typing import NamedTuple\n\n\nclass P(NamedTuple):\n    x: int\n\n    def f(self):\n        return self.y\n", False),
    ("import os.path\n\n\ndef f():\n    return os.path.joinn('a')\n", False),
    ("import tkinter\n\n\ndef f():\n    tkinter.sys.exitt(0)\n", False),
    ("from tkinter import *\n\n\ndef f():\n    return Buton()\n", False),
    ("from tkinter import *\n\n\ndef f():\n    return Button()\n", True),
    ("import os\n\n\ndef a(os):\n    return os\n\n\ndef b():\n    return os.path.joinn('x')\n", False),
    ("import os\n\n\ndef f():\n    try:\n        return os.getcwdd()\n    except Exception:\n        return None\n", False),
    ("import os\n\n\ndef f():\n    if hasattr(os, 'getuidx'):\n        return 1\n    else:\n        return os.getuidx()\n", False),
    ("import os\nimport sys\n\n\ndef f():\n    if sys.platform != 'win32':\n        return os.getuidx()\n    return 0\n", True),
    ("from typing import NamedTuple\n\n\nclass P(NamedTuple):\n    x: int\n\n    def moved(self):\n"
     "        return self._replace(x=self.x + 1)._asdict()\n", True),
    ("import enum\n\n\nclass M(enum.Enum):\n    X = 1\n\n    def raw(self):\n        return self._value_\n", True),
    ("class A:\n    def __init__(self, **kw):\n        for k, v in kw.items():\n            setattr(self, k, v)\n\n\n"
     "class B:\n    def f(self):\n        return self.nothere\n", False),
    ("class S:\n    def bump(self):\n        self.score += 1\n", False),
    ("import random\n\n\nclass R:\n    def choise(self, xs):\n        return xs[0]\n\n\nrandom = R()\n\n\n"
     "def f():\n    return random.choise([1])\n", True),
    ("class A:\n    def __init__(self, **kw):\n        for k, v in kw.items():\n            setattr(self, k, v)\n\n"
     "    def size(self):\n        return self.rows\n", True),
    ("import tkinter as tk\nif not hasattr(tk, 'zork'):\n    tk.zork()\n", False),
    ("import tkinter as tk\nif not hasattr(tk, 'zork'):\n    pass\nelse:\n    tk.zork()\n", True),
    ("import os\nx = hasattr(os, 'getuidx') and os.getuidx()\n", True),
    ("import os\nx = os.getuidx() if hasattr(os, 'getuidx') else 0\n", True),
    ("import os\nx = 0 if hasattr(os, 'getuidx') else os.getuidx()\n", False),
    ("import time\nfrom datetime import time\nx = time.max\n", True),
    ("import tkinter as tk\nimport ttkbootstrap as tk\nx = tk.Window\n", True),
    ("import time\nx = time.sleeep\n", False),
    ("try:\n    import random as rng\nexcept ImportError:\n    import os as rng\nx = rng.choice([1])\n", True),
    ("import json\nimport json.decoder\nprint(json.nope)\n", False),
    ("import json.decoder as jd\nprint(jd.nope)\n", True),
    ("import random\nx = 1\nif hasattr(random, 'nope') or x:\n    random.nope()\n", False),
    ("import random\nif getattr(random, 'nope', None) is None:\n    random.nope()\n", False),
    ("import random\nx = 1\nif x and hasattr(random, 'nope'):\n    random.nope()\n", True),
    ("import tkinter as tk\nif getattr(tk, 'Nope', None) is not None:\n    tk.Nope()\n", True),
    ("import tkinter as tk\nif hasattr(tk, 'Nope') == True:\n    tk.Nope()\n", True),
    ("import tkinter as tk\nif bool(hasattr(tk, 'Nope')):\n    tk.Nope()\n", True),
    ("import tkinter as tk\nif (ok := hasattr(tk, 'Nope')):\n    tk.Nope()\n", True),
    ("import tkinter as tk\nif getattr(tk, 'Nope', None) is None:\n    tk.Nope()\n", False),
    ("import tkinter as tk\nif hasattr(tk, 'Nope') is not None:\n    tk.Nope()\n", False),
])
def test_check_names_reads_python_as_it_runs(tmp_path, code, ok):
    (tmp_path / "m.py").write_text(code, encoding="utf-8")
    got = _check_module().check_names(tmp_path, ["m.py"])
    assert got[0] is ok, got


def test_check_names_reads_a_file_in_a_subfolder_under_its_own_path(tmp_path):
    check = _check_module()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "g.py").write_text("from tkinter import *\nmessagebox.showinfo('a', 'b')\n", encoding="utf-8")
    got = check.check_names(tmp_path, ["sub/g.py"])
    assert got[0] is False and "sub/g.py:2: undefined name messagebox" in got[1], got
    (tmp_path / "sub" / "g.py").write_text("print(undefined_x)\n", encoding="utf-8")
    got = check.check_names(tmp_path, ["sub/g.py"], {"sub/g.py": "print(undefined_x)\n"})
    assert got[0] is True, got


def test_check_names_imports_no_module_outside_its_list(tmp_path, monkeypatch):
    import importlib
    check = _check_module()
    real, asked = importlib.import_module, []

    def guarded(name, *a, **k):
        asked.append(name)
        if name not in check.NAMES_MODULES:
            raise AssertionError(f"imported {name}")
        return real(name, *a, **k)
    monkeypatch.setattr(importlib, "import_module", guarded)
    (tmp_path / "m.py").write_text("import tkinter.__main__\nimport tkinter as tk\n\n\ndef f():\n"
                                   "    return tk.__main__.main, tk.messagebox\n", encoding="utf-8")
    ok, detail = check.check_names(tmp_path, ["m.py"])
    assert ok is False and "has no __main__" in detail and asked and "tkinter.__main__" not in asked, (detail, asked)


def test_check_names_is_an_error_when_ruff_does_not_run(tmp_path, monkeypatch):
    check = _check_module()
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    real_run = check.subprocess.run

    def no_ruff(cmd, *a, **k):
        if "ruff" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "No module named ruff")
        return real_run(cmd, *a, **k)
    monkeypatch.setattr(check.subprocess, "run", no_ruff)
    with pytest.raises(RuntimeError, match="ruff did not run"):
        check.check_names(tmp_path, ["m.py"])


def test_check_names_leaves_out_only_a_line_the_fixture_had(tmp_path):
    fx = "class B:\n    def __init__(self):\n        self.root = None\n\n    def go(self):\n        print(cells)\n"
    (tmp_path / "b.py").write_text(fx, encoding="utf-8")
    check = _check_module()
    assert check.check_names(tmp_path, ["b.py"], {"b.py": fx})[0] is True
    (tmp_path / "b.py").write_text(fx.replace("print(cells)", "print(self_cells)"), encoding="utf-8")
    got = check.check_names(tmp_path, ["b.py"], {"b.py": fx.replace("print(cells)", "self.self_cells = 1")})
    assert got[0] is False and "self_cells" in got[1], got
    click = "class C:\n    def on_click(self, index):\n        return index + 1\n"
    (tmp_path / "b.py").write_text(click.replace("(self, index)", "(self, idx)"), encoding="utf-8")
    got = check.check_names(tmp_path, ["b.py"], {"b.py": click + "def broken(:\n"})
    assert got[0] is False and "undefined name index" in got[1], got
    box = "import tkinter as tk\nfrom tkinter import messagebox\n\n\ndef f():\n    tk.messagebox.showinfo('a', 'b')\n"
    (tmp_path / "b.py").write_text(box.replace("from tkinter import messagebox\n", ""), encoding="utf-8")
    got = check.check_names(tmp_path, ["b.py"], {"b.py": box + "def broken(:\n"})
    assert got[0] is False and "has no messagebox" in got[1], got
    (tmp_path / "b.py").write_text(fx + "        return len(cells)\n", encoding="utf-8")
    got = check.check_names(tmp_path, ["b.py"], {"b.py": fx})
    assert got[0] is False and "b.py:7: undefined name cells" in got[1] and "b.py:6" not in got[1], got
    same = 'def a(board):\n    return board.count("X")\n'
    (tmp_path / "b.py").write_text(same + '\n\ndef b():\n    return board.count("X")\n', encoding="utf-8")
    got = check.check_names(tmp_path, ["b.py"], {"b.py": same})
    assert got[0] is False and "b.py:6: undefined name board" in got[1], got


def test_repair_names_leaves_out_a_problem_the_fixture_already_had(tmp_path):
    code = TKH + "class Bot:\n    def pick(self, cells):\n        return random.choice(cells)\n"
    assert _names(tmp_path, code)["pass"] is True
    (tmp_path / "b").mkdir()
    assert _names(tmp_path / "b", code, fixture=TKH + "import random\n" + code[len(TKH):])["pass"] is False


@pytest.mark.parametrize("broken,fix", [
    ("class A:\n    DATA = [\n1, 2,\n    ]\n\n    def f(self):\n        return 1\n\n\ndef f():\n    return 2\n\n\n"
     "def broken(:\n    pass\n", ("def broken(:", "def broken():")),
])
def test_repair_kept_reads_lines_inside_brackets_as_one_statement(tmp_path, broken, fix):
    kept = _kept(tmp_path, broken, broken.replace(*fix))
    assert kept["pass"] is True, kept


def test_repair_kept_scans_a_long_run_of_decorator_lines_in_an_open_bracket_quickly():
    import time
    check = _check_module()
    for unit in ("@a\n  b\n", "@a\n\n", "@a\n# c\n"):
        text = "x = (\n" + unit * 4000
        start = time.monotonic()
        check._scan(text)
        assert time.monotonic() - start < 2.0, unit


@pytest.mark.parametrize("broken,fixed,needle", [
    ("def total(xs):\n    return sum(x for x in xs\nif x > 0)\n\n\ndef broken(:\n    pass\n",
     "def total(xs):\n    return sum(x for x in xs\nif x > 1)\n\n\ndef broken():\n    pass\n", "changed total"),
    ("import functools\n\n\nclass Board:\n    def size(self):\n        return dict(\n            n=3,\n        )\n\n"
     "    @functools.lru_cache(maxsize=None)\n    def cells(self):\n        return 9\n\n    def broken(self:\n        pass\n",
     "import functools\n\n\nclass Board:\n    def size(self):\n        return dict(\n            n=3,\n        )\n\n"
     "    def cells(self):\n        return 9\n\n    def broken(self):\n        pass\n", "changed Board.cells"),
    ("import functools\n\n\nclass Board:\n    @functools.lru_cache(\n        maxsize=None,\n    )\n    def cells(self):\n"
     "        return 9\n\n    def broken(self:\n        pass\n",
     "import functools\n\n\nclass Board:\n    def cells(self):\n        return 9\n\n    def broken(self):\n        pass\n",
     "changed Board.cells"),
])
def test_repair_kept_sees_a_change_after_a_continuation_line(tmp_path, broken, fixed, needle):
    kept = _kept(tmp_path, broken, fixed)
    assert kept["pass"] is False and needle in kept["detail"], kept


UNCLOSED = 'def a():\n    print("hi"\n\ndef b():\n    return 1\n\nclass C:\n    def m(self):\n        return 2\n'
CONFIG = "CONFIG = dict(a=1\n\n" + "".join(f"def f{i}(x):\n    return x + {i}\n\n" for i in range(12))
STRAY = "class G:\n    def a(self):\n        x = (1,\n\n    def b(self):\n        return 2\n)\n"
LAST = "class G:\n    def a(self):\n        return (1,\n\nif __name__ == '__main__':\n    G().a()\n    print('one')\n    print('two')\n"
DECO_STRING = 'import functools\n\n\n@functools.lru_cache(maxsize=int("""\n8\n"""))\ndef f():\n    return 1\n\n\ndef broken(:\n    pass\n'
DECO_OPEN = ("import functools\n\n\nclass G:\n    def a(self):\n        x = foo(1,\n\n    @functools.cache\n"
             "    def b(self):\n        return 2\n\n    def c(self):\n        return 3\n\n    def d(self):\n        return 4\n")
DECO_GAP = ("class A:\n    x = foo(1,\n    @staticmethod\n    # the cell size\n\n    def m():\n        return 1\n\n"
            "    def n(self):\n        return 2\n")
DECO_ARGS = ("class A:\n    x = foo(1,\n    @deco(\n        1,\n    )\n    def m():\n        return 1\n\n"
             "    def n(self):\n        return 2\n")
OTHERS = "".join(f"\n    def m{k}(self):\n        return {k}\n" for k in range(30))
BODY = ["x = 1", "y = 2", "z = 3", "w = 4", "return x + y + z + w"]
TAB_BODY = "class G:\n    def a(self):\n" + "".join("\t" + ln + "\n" for ln in BODY) + OTHERS
FLAT_BODY = "class G:\n    def a(self):\n" + "".join("    " + ln + "\n" for ln in BODY) + OTHERS
BODY_GUTTED = "class G:\n    def a(self):\n        pass\n" + OTHERS
BODY_FIXED = "class G:\n    def a(self):\n" + "".join("        " + ln + "\n" for ln in BODY) + OTHERS
FSTR_FIELD = 'def f(d):\n    return f"{\nd["a"]\n} ("\n\n\ndef g():\n    return 1\n\n\ndef broken() pass\n'
COL0_CALL = "def f():\n    return dict(\nk=1,\n    )\n\n\ndef g():\n    return 1\n\n\ndef broken(:\n    pass\n"
AT_HELP = ('import functools\n\n\ndef usage():\n    print("""\n@play  start a game\n@quit  leave\n""")\n\n\n'
           '@functools.cache\ndef score(n):\n    return n * 2\n\n\ndef broken(:\n    pass\n')
LAST_PLAIN = "def a():\n    return (1,\n\nx = 1\nprint(x)\nprint(x + 1)\n"
HEADER_IN = "class G:\n    def a(self):\n        x = (1,\n        if x:\n            pass\n\n    def b(self):\n        return 2\n)\n"
FSTRING = "def label(d):\n    return f\"{d[\"(\"]}\"\n\n\ndef keep():\n    return 1\n\n\ndef broken(:\n    pass\n"


@pytest.mark.parametrize("broken,fixed,ok,needle", [
    (UNCLOSED, UNCLOSED.replace('print("hi"', 'print("hi")'), True, ""),
    (UNCLOSED, UNCLOSED.replace('print("hi"', 'print("hi")').replace("def b():\n    return 1\n", "def b():\n    return 2\n"),
     False, "changed b"),
    (CONFIG, CONFIG.replace("dict(a=1\n", "dict(a=1)\n"), True, ""),
    (CONFIG, CONFIG.replace("dict(a=1\n", "dict(a=1)\n").replace("def f5(x):\n    return x + 5\n\n", ""), False, "lost f5"),
    (FSTRING, FSTRING.replace("def broken(:", "def broken():"), True, ""),
    (FSTRING, FSTRING.replace("def broken(:", "def broken():").replace("return 1", "return 2"), False, "changed keep"),
    (STRAY, STRAY.replace("(1,\n", "(1,)\n").replace("\n)\n", "\n"), True, ""),
    (STRAY, "class G:\n    def a(self):\n        x = (1,)\n", False, "lost G.b"),
    (LAST, LAST.replace("(1,\n", "(1,)\n"), True, ""),
    (DECO_STRING, DECO_STRING.replace("def broken(:", "def broken():"), True, ""),
    (AT_HELP, AT_HELP.replace("@functools.cache\n", "").replace("def broken(:", "def broken():"), False, "changed score"),
    (LAST_PLAIN, LAST_PLAIN.replace("(1,\n", "(1,)\n"), True, ""),
    (HEADER_IN, HEADER_IN.replace("(1,\n", "(1,)\n").replace("\n)\n", "\n"), True, ""),
    (HEADER_IN, HEADER_IN.replace("(1,\n", "(1,)\n").replace("\n)\n", "\n").replace("    def b(self):\n        return 2\n", ""),
     False, "lost G.b"),
    (FSTR_FIELD, FSTR_FIELD.replace('d["a"]', 'd["b"]').replace("def broken() pass", "def broken():\n    pass"), False,
     "changed f"),
    (COL0_CALL, COL0_CALL.replace("k=1", "k=2").replace("def broken(:", "def broken():"), False, "changed f"),
    (COL0_CALL, COL0_CALL.replace("def broken(:", "def broken():"), True, ""),
    (DECO_OPEN, DECO_OPEN.replace("foo(1,", "foo(1)"), True, ""),
    (DECO_OPEN, DECO_OPEN.replace("foo(1,", "foo(1)").replace("    @functools.cache\n", ""), False, "changed G.b"),
    (TAB_BODY, BODY_GUTTED, False, "G.a shrank"),
    (TAB_BODY, BODY_FIXED, True, ""),
    (FLAT_BODY, BODY_GUTTED, False, "G.a shrank"),
    (FLAT_BODY, BODY_FIXED, True, ""),
    (DECO_GAP, DECO_GAP.replace("foo(1,", "foo(1)"), True, ""),
    (DECO_ARGS, DECO_ARGS.replace("foo(1,", "foo(1)"), True, ""),
])
def test_repair_kept_reads_a_fixture_with_an_unclosed_bracket_or_a_nested_fstring(tmp_path, broken, fixed, ok, needle):
    kept = _kept(tmp_path, broken, fixed)
    assert kept["pass"] is ok and needle in kept["detail"], kept


def _read_rows(output: str, edit_old: str, trim: bool | None) -> list[dict]:
    from localm.plugins.coder.agent.execution import _event_output
    rows = [{"type": "turn", "turn": 1},
            {"type": "tool_call", "tool": "read_file", "args": {"path": "app.py"}, "call_id": "r1"},
            {"type": "tool_result", "tool": "read_file", "call_id": "r1", "ok": True,
             "output": _event_output(output)}]
    if trim is not None:
        rows.append({"type": "context_trim", "call_id": "r1" if trim else "r0"})
    return rows + [{"type": "turn", "turn": 2},
                   {"type": "tool_call", "tool": "edit_file", "args": {"path": "app.py", "old": edit_old, "new": "pass"}},
                   {"type": "final", "success": True}]


@pytest.mark.parametrize("where,trim,unseen,undetermined", [
    ("head", None, 0, 0), ("head", True, 0, 0), ("head", False, 0, 0),
    ("across", None, 0, 1), ("across", True, 1, 0), ("across", False, 0, 0),
    ("middle", None, 0, 1), ("middle", True, 1, 0), ("middle", False, 0, 0),
])
def test_events_a_big_read_counts_the_trimmed_head_as_seen_and_the_rest_by_the_trim(tmp_path, where, trim, unseen,
                                                                                     undetermined):
    from localm.plugins.coder.tools.files import tool_read_file
    text = "".join(f"value_{n:04d} = compute_thing({n}) + 1  # pad\n" for n in range(1, 171))
    (tmp_path / "app.py").write_text(text, encoding="utf-8")
    res = tool_read_file(tmp_path, "app.py")
    block = res.to_xml("read_file")
    assert len(block) > 6000 and not res.truncated
    head_end = 3000 - block.index(res.output)
    start = res.output.index(text)
    lines, ends, pos = text.splitlines(), [], start
    for line in lines:
        pos += len(line) + 1
        ends.append(pos)
    cut = next(i for i, e in enumerate(ends) if e > head_end)
    first = {"head": cut - 4, "across": cut - 1, "middle": cut + 30}[where]
    old = "\n".join(lines[first:first + 3])
    rows = _read_rows(res.output, old, trim)
    ok, detail, stats = _check_module().check_events(_events(tmp_path, rows), {"app.py": text}, "")
    assert (stats["unseen"], stats["undetermined"]) == (unseen, undetermined), detail


def test_events_a_read_just_over_the_trim_size_is_not_counted_as_whole(tmp_path):
    from localm.plugins.coder.tools.files import tool_read_file
    for n in range(5700, 6100):
        text = ("x = 1\n" * 2000)[:n - 1] + "\n"
        text = text[:3600] + "\nmiddle_line = 42\n" + text[3600:]
        (tmp_path / "app.py").write_text(text, encoding="utf-8")
        res = tool_read_file(tmp_path, "app.py")
        if 6000 < len(res.to_xml("read_file")) <= 6010:
            break
    else:
        raise AssertionError("no file size gives a block just over 6000 characters")
    rows = _read_rows(res.output, "middle_line = 42", None)
    ok, detail, stats = _check_module().check_events(_events(tmp_path, rows), {"app.py": text}, "")
    assert stats["undetermined"] == 1 and stats["unseen"] == 0, (len(res.to_xml("read_file")), detail)


def test_events_a_read_after_an_unnoticed_change_credits_what_it_showed(tmp_path):
    fixture = "class Game:\n    def __init__(self):\n        self.board = [None]*9\n        self.turn = 'X'\n"
    now = 'class Game:\n    def __init__(self):\n        self.board = [None] * 9\n        self.turn = "X"\n'
    rows = [{"type": "turn", "turn": 1},
            {"type": "tool_call", "tool": "run_shell", "args": {"command": "python -m black ."}, "call_id": "s1"},
            {"type": "tool_result", "tool": "run_shell", "call_id": "s1", "ok": True, "output": "reformatted 1 file"},
            {"type": "turn", "turn": 2},
            {"type": "tool_call", "tool": "read_file", "args": {"path": "app.py"}, "call_id": "r2"},
            {"type": "tool_result", "tool": "read_file", "call_id": "r2", "ok": True, "output": now},
            {"type": "turn", "turn": 3},
            {"type": "tool_call", "tool": "edit_file", "args": {"path": "app.py", "old": 'self.turn = "X"', "new": "x"}},
            {"type": "final", "success": True}]
    ok, detail, stats = _check_module().check_events(_events(tmp_path, rows), {"app.py": fixture}, "")
    assert ok is True and stats["unseen"] == 0, detail


@pytest.mark.parametrize("feedback,ok", [(True, True), (False, False)])
def test_events_the_goal_loop_feedback_counts_as_seen(tmp_path, feedback, ok):
    line = '            raise ValueError("bad move")'
    assert line in GOOD
    rows = [{"type": "turn", "turn": 1}]
    if feedback:
        rows.append({"type": "goal_feedback", "text": "The check failed:\n  File \"tic_tac_toe.py\", line 9\n" + line + "\n"})
    rows += [{"type": "turn", "turn": 2},
             {"type": "tool_call", "tool": "edit_file",
              "args": {"path": "tic_tac_toe.py", "old": line, "new": line.replace("bad", "illegal")}},
             {"type": "tool_result", "tool": "edit_file", "ok": True, "output": "ok"},
             {"type": "final", "success": True}]
    events = _events_report(tmp_path, rows)
    assert events["pass"] is ok, events


def test_events_an_edit_across_grep_context_groups_counts_as_seen(tmp_path):
    from localm.plugins.coder.tools.files import tool_grep
    text = 'import os\n\nclass Game:\n    def __init__(self):\n        self.board = [None] * 9\n        self.turn = "X"\n\n' \
           '    def move(self, i):\n        self.board[i] = self.turn\n'
    (tmp_path / "app.py").write_text(text, encoding="utf-8")
    res = tool_grep(tmp_path, "board", path="app.py")
    rows = [{"type": "turn", "turn": 1},
            {"type": "tool_call", "tool": "grep", "args": {"pattern": "board", "path": "app.py"}, "call_id": "g1"},
            {"type": "tool_result", "tool": "grep", "call_id": "g1", "ok": True, "output": res.output},
            {"type": "turn", "turn": 2},
            {"type": "tool_call", "tool": "edit_file", "args": {"path": "app.py", "new": "x",
                                                                "old": '        self.turn = "X"\n\n    def move(self, i):'}},
            {"type": "final", "success": True}]
    ok, detail, stats = _check_module().check_events(_events(tmp_path, rows), {"app.py": text}, "")
    assert ok is True and stats["unseen"] == 0, detail


def test_check_a_missing_game_file_fails_the_check(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    code, rep = report(tmp_path, app)
    assert code == 1 and rep["checks"]["file"]["pass"] is False and "missing" in rep["checks"]["file"]["detail"], rep


def test_run_an_error_is_neither_judged_nor_a_failed_attempt(tmp_path, monkeypatch, capsys):
    s1_run = _runner()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(s1_run, "_step", lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(s1_run, "_one_run", lambda log, k, *a: {"run": k, "pass": False,
                                                                 "error": "the judge failed (exit 2; see steps.log)"})
    work = tmp_path / "work"
    got = s1_run.main(["--source", str(tmp_path), "--model-file", str(model), "--work", str(work)])
    data = json.loads((work / "summary.json").read_text(encoding="utf-8"))
    assert got == 2 and data["of"] == 0 and data["error"].startswith("the judge failed"), data
    assert "S1 ERROR" in capsys.readouterr().out


def test_run_a_worker_that_died_loading_or_serving_is_errored(tmp_path):
    s1_run = _runner()
    (tmp_path / "logs").mkdir()
    marks = s1_run._log_marks(tmp_path)
    (tmp_path / "logs" / "localm_1.log").write_text(
        "ERROR localm: load failed: The native model-loading process crashed (exit code -1073741819) while loading.\n"
        "RuntimeError: The model process crashed (exit code 3221225477) while handling 'tokenize'.\n", encoding="utf-8")
    assert len(s1_run._worker_deaths(tmp_path, marks)) == 2


def test_run_refuses_a_negative_max_errored(tmp_path, monkeypatch, capsys):
    s1_run = _runner()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    attempts = []
    monkeypatch.setattr(s1_run, "_one_run", lambda *a: attempts.append(1) or {"run": 1, "pass": True})
    got = s1_run.main(["--source", str(tmp_path), "--model-file", str(model), "--work", str(tmp_path / "w"),
                       "--max-errored", "-1"])
    assert got == 2 and attempts == [] and "--max-errored must be at least 0" in capsys.readouterr().err


def test_run_resolves_a_relative_source(tmp_path, monkeypatch):
    s1_run = _runner()
    (tmp_path / "src").mkdir()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    seen = []

    def step(log, name, cmd, *a, **k):
        if name.endswith("fixture"):
            seen.append(cmd[cmd.index("--source") + 1])
            Path(cmd[cmd.index("--record") + 1]).write_text(json.dumps({"task": "t"}), encoding="utf-8")
        return subprocess.CompletedProcess([], 0, "", "")
    monkeypatch.setattr(s1_run, "_step", step)
    monkeypatch.chdir(tmp_path)
    s1_run.main(["--source", "src", "--model-file", str(model), "--work", str(tmp_path / "w")])
    assert seen and Path(seen[0]).is_absolute() and Path(seen[0]) == (tmp_path / "src").resolve()


SHOW_WINDOWS = """import sys, tkinter as tk, tkinter.dialog
from tkinter import colorchooser, filedialog, messagebox, simpledialog
root = tk.Tk()
out = {}
root.eval("tk::PlaceWindow . center"); root.deiconify(); root.tk.call("wm", "d", "."); root.tk.eval("wm deic .")
root.wm_state("normal"); root.tk.eval("wm stat . zoomed"); root.iconify(); root.tk.call("wm", "iconi", ".")
out["recorded"] = root.state()
root.tk.eval("wm stat . zoom"); out["set"] = root.state(); root.iconify()
top = tk.Toplevel(root); top.tk.call("wm", "state", top._w, "normal")
root.tk.eval("toplevel .tcltop"); root.tk.call("wm", "deiconify", ".tcltop")
f = tk.Frame(root); root.tk.call("wm", "manage", f._w)
m = tk.Menu(root, tearoff=1); m.add_command(label="a")
m.post(10, 10); m.tk_popup(10, 10); root.tk.eval(m._w + " post 5 5"); root.tk.eval("tk_popup %s 1 1" % m._w); m.invoke(0)
if sys.argv[1] == "py":
    out["dialogs"] = (messagebox.askyesno("q", "q?"), filedialog.askopenfilename(), colorchooser.askcolor(),
                      tkinter.dialog.Dialog(root, title="t", text="x", bitmap="", default=1, strings=("a", "b")).num,
                      simpledialog.askstring("n", "name?", parent=root), simpledialog.askinteger("n", "n?", parent=root))
else:
    out["dialogs"] = (root.tk.call("tk_messageBox", "-message", "hi", "-type", "yesno"), root.tk.eval("tk_getOpenFile"),
                      root.tk.eval("tk_chooseDirectory"), root.tk.call("tk_dialog", ".d", "T", "Quit?", "", 0, "Yes", "No"),
                      str(root.tk.call("tk", "fontchooser", "show")))
root.bell(); root.focus_force(); top.grab_set()
root.update_idletasks()
tops = [w for w in root.tk.splitlist(root.tk.eval("winfo children .")) if root.tk.eval("winfo toplevel " + w) == w]
root.clipboard_clear(); root.clipboard_append("s1")
out["clip"] = (root.clipboard_get(), root.tk.eval("::tk::GetSelection . CLIPBOARD"))
out["fresh"] = tk.Toplevel(root).state()
out["safe"] = (root.tk.eval("interp create -safe safe1"), root.tk.eval("safe1 eval {info commands ::_s1::loop}"))
t2 = tk.Toplevel(root); t2.overrideredirect(True); out["states"] = []
for v in ("icon", "ic", "i", "n", "z", "w", "zoomed"):
    t2.tk.call("wm", "state", t2._w, v); out["states"].append(root.tk.call("::_s1_wm", "state", t2._w))
out["shown"] = sorted(w for w in [".", *tops] if root.tk.call("winfo", "ismapped", w)
                      or (root.tk.call("winfo", "class", w) != "Menu" and root.tk.call("::_s1_wm", "state", w) != "withdrawn"))
print(out, flush=True)
tk.Label(root, text="x").pack()
root.wait_variable(tk.IntVar(root))
"""


@pytest.mark.parametrize("dialogs,answers", [
    ("py", (True, "", (None, None), 1, "Player", 1)),
    ("tcl", ("yes", "", "", 0, "")),
])
def test_real_tk_keeps_every_window_unseen_and_answers_every_dialog(tmp_path, dialogs, answers):
    _needs_real_tk()
    script = tmp_path / "show.py"
    script.write_text(SHOW_WINDOWS, encoding="utf-8")
    (tmp_path / "w").mkdir()
    r = _headless_module().run_headless(script, [dialogs], cwd=tmp_path / "w", timeout=60, window="gui")
    assert r.returncode == 3 and r.stdout.strip(), (r.returncode, r.stdout, r.stderr[-600:])
    out = ast.literal_eval(r.stdout.strip().splitlines()[-1])
    assert out == {"recorded": "iconic", "set": "zoomed", "dialogs": answers, "clip": ("s1", "s1"), "fresh": "normal", "safe": ("safe1", "::_s1::loop"),
                   "states": ["withdrawn"] * 7, "shown": []}, out


LATE_TK = """import os, sys, tkinter
how = sys.argv[1]
if how == "tkapp":
    u = tkinter.Tk(useTk=False)
    u.tk.loadtk()
    app = u.tk
else:
    r = tkinter.Tk()
    dll = os.path.join(sys.base_prefix, "DLLs", "tk86t.dll")
    r.tk.eval("set ::env(TCL_LIBRARY) $::tcl_library; set ::env(TK_LIBRARY) $::tk_library; interp create x")
    r.tk.call("load", dll, "Tk", "x")
    app = None
app_eval = (lambda s: app.eval(s)) if app else (lambda s: r.tk.eval("x eval {" + s + "}"))
app_eval("wm deiconify .")
app_eval("update idletasks")
app_eval("menu .m")
print(app_eval("::_s1_wm state ."), app_eval("winfo ismapped ."), app_eval("info body ::tk_popup"),
      app_eval("lindex [interp alias {} .m] 0"))
"""


@pytest.mark.parametrize("how", ["tkapp", "interp"])
def test_real_tk_guards_tk_loaded_into_any_interpreter(tmp_path, how):
    _needs_real_tk()
    if how == "interp" and not (Path(sys.base_prefix) / "DLLs" / "tk86t.dll").is_file():
        pytest.skip("this Python has no Tk library to load by path")
    script = tmp_path / "late.py"
    script.write_text(LATE_TK, encoding="utf-8")
    (tmp_path / "w").mkdir()
    r = _headless_module().run_headless(script, [how], cwd=tmp_path / "w", timeout=60, window="gui")
    assert r.stdout.split() == ["withdrawn", "0", "return", "::_s1::menucmd"], (r.returncode, r.stdout, r.stderr[-600:])


def test_real_tk_refuses_windows_in_the_python_processes_the_program_starts(tmp_path):
    _needs_real_tk()
    script = tmp_path / "parent.py"
    script.write_text("import subprocess, sys\nr = subprocess.run([sys.executable, '-c', 'import tkinter; tkinter.Tk()'],"
                      " capture_output=True, text=True)\nprint(r.returncode, r.stderr.strip().splitlines()[-1])\n",
                      encoding="utf-8")
    (tmp_path / "w").mkdir()
    r = _headless_module().run_headless(script, [], cwd=tmp_path / "w", timeout=60, window="gui")
    assert r.stdout.strip() == "3 HEADLESS: a window was opened", (r.returncode, r.stdout, r.stderr[-600:])


def test_real_tk_keeps_a_window_unseen_when_tk_is_loaded_later(tmp_path):
    _needs_real_tk()
    script = tmp_path / "late.py"
    script.write_text("import tkinter\nt = tkinter.Tcl()\nprint(t.eval('expr 1+1'))\nt.loadtk()\n"
                      "t.tk.call('wm', 'deiconify', '.')\nt.tk.call('update', 'idletasks')\n"
                      "print(t.tk.call('::_s1_wm', 'state', '.'), t.tk.call('winfo', 'ismapped', '.'))\n", encoding="utf-8")
    (tmp_path / "w").mkdir()
    r = _headless_module().run_headless(script, [], cwd=tmp_path / "w", timeout=60, window="gui")
    assert r.stdout.split() == ["2", "withdrawn", "0"], (r.returncode, r.stdout, r.stderr[-600:])


@pytest.mark.parametrize("stderr,needle", [("x\nHEADLESS: timed out\n", "within 30 s"), ("exit soon\n", "exit 124")])
def test_check_gui_tells_a_timeout_from_an_exit_code(tmp_path, monkeypatch, stderr, needle):
    check = _check_module()
    monkeypatch.setattr(check, "run_headless", lambda *a, **k: subprocess.CompletedProcess([], 124, "", stderr))
    ok, detail = check.check_gui(tmp_path, "g.py")
    assert ok is False and needle in detail, detail


def test_check_reports_an_error_when_the_real_tkinter_cannot_start(tmp_path, monkeypatch):
    check = _check_module()
    app = app_with(tmp_path, GOOD)
    line = check.NO_DISPLAY_LINE + ": no display name and no $DISPLAY environment variable"
    monkeypatch.setattr(check, "run_headless", lambda *a, **k: subprocess.CompletedProcess(
        [], check.NO_DISPLAY_EXIT, "", line + "\n"))
    out = tmp_path / "rep.json"
    got = check.main(["--app", str(app), "--runs", "1", "--json", str(out)])
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert got == 2 and rep["checks"]["gui"]["pass"] is None and "no display" in rep["checks"]["gui"]["detail"], rep


def test_real_tk_without_a_display_says_so(tmp_path):
    if _real_tk():
        pytest.skip("a display exists here")
    script = tmp_path / "t.py"
    script.write_text("import tkinter\ntkinter.Tk()\n", encoding="utf-8")
    (tmp_path / "w").mkdir()
    h = _headless_module()
    r = h.run_headless(script, [], cwd=tmp_path / "w", timeout=30, window="gui")
    assert r.returncode == h.NO_DISPLAY_EXIT and h.NO_DISPLAY_LINE in r.stderr, (r.returncode, r.stderr[-400:])
