# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a Python program with tkinter windows refused, for headless scenario checks.

`run_headless(script, args)` starts a child interpreter that installs a stand-in `tkinter`
package before running *script*: importing tkinter and its submodules works, any other name
in it is a stand-in object that accepts every call, attribute and item access, but creating a
window (`Tk()`, `Toplevel()`) writes `HEADLESS: a window was opened` to stderr and ends the
process at once with exit code 3 (`os._exit`, so no `except` in the program can catch it).

Options:
  window="raise"   a window raises `SystemExit(3)` instead, for probes that call methods one
                   by one and must survive a dialog;
  window="noui"    any call of a tkinter object (a widget, a variable, a message box) counts
                   as opening a window, since real tkinter builds a default root for it;
  track_game=True  the child records the instances `cpu_move` (defined in *script*) is called
                   on; when it exits normally it writes {"calls", "instances", "outcome"} to a
                   report file the program is not told about (outcome: "X", "O", "DRAW" or None,
                   from `winner()` / `is_draw()` of the last such instance); the result's
                   `game` attribute holds that dict, or None when no report was written.
Setting `tkinter._s1_strict[0] = True` makes every later use of a stand-in object raise
`RuntimeError("tkinter used")`. A timeout kills the child's whole process tree. The report
file lives in a temporary folder beside *cwd*, removed before `run_headless` returns.

`refusal_source()` is the stand-in as a module body, for a `sitecustomize.py` that refuses
windows in every Python process started with its folder on PYTHONPATH.
Run as `python _headless.py <script> [args...]` it runs the script under the stand-in and passes
its output and exit code through.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WINDOW_EXIT = 3

_STANDIN = r'''
import importlib.abc, importlib.machinery, os, sys, types

_S1_STRICT = [False]
_S1_WINDOW = os.environ.get("S1_HEADLESS_WINDOW", "exit")

def _s1_window():
    sys.stderr.write("HEADLESS: a window was opened\n")
    sys.stderr.flush()
    if _S1_WINDOW == "raise":
        raise SystemExit(%(code)d)
    sys.stdout.flush()
    os._exit(%(code)d)

def _s1_check():
    if _S1_STRICT[0]:
        raise RuntimeError("tkinter used")

class _Any:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k):
        _s1_check()
        if _S1_WINDOW == "noui":
            _s1_window()
        return _Any()
    def __getattr__(self, name): _s1_check(); return _Any()
    def __iter__(self): _s1_check(); return iter(())
    def __getitem__(self, key): _s1_check(); return _Any()
    def __setitem__(self, key, value): _s1_check()
    def __str__(self): return ""
    def __bool__(self): return False
    def __int__(self): return 0
    def __mro_entries__(self, bases): return (object,)

class _Window:
    def __init__(self, *a, **k):
        _s1_window()

def _module(name):
    m = types.ModuleType(name)
    m.__path__ = []
    m.Tk = m.Toplevel = _Window
    m.TclError = type("TclError", (Exception,), {})
    m._s1_strict = _S1_STRICT
    def _attr(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        _s1_check()
        return _Any()
    m.__getattr__ = _attr
    return m

class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name in ("tkinter", "_tkinter") or name.startswith("tkinter."):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None
    def create_module(self, spec):
        return _module(spec.name)
    def exec_module(self, module):
        pass

if not any(type(f).__name__ == "_Finder" for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
'''

_RUNNER = r'''
import atexit, json, os, runpy, sys
_report = sys.argv[1]
script = os.path.abspath(sys.argv[2])
sys.argv = sys.argv[2:]
try:
    sys.orig_argv[:] = [a for a in sys.orig_argv if a != _report]
except AttributeError:
    pass
if _report != "-":
    _seen = []
    def _prof(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "cpu_move" \
                and os.path.abspath(frame.f_code.co_filename) == script:
            _seen.append(frame.f_locals.get("self"))
    def _write():
        sys.setprofile(None)
        rec = {"calls": len(_seen), "instances": len({id(o) for o in _seen}), "outcome": None}
        if _seen:
            g = _seen[-1]
            try:
                w = g.winner()
                rec["outcome"] = w if w in ("X", "O") else ("DRAW" if g.is_draw() else None)
            except Exception as exc:
                rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        with open(_report, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
    sys.setprofile(_prof)
    atexit.register(_write)
runpy.run_path(script, run_name="__main__")
'''


def refusal_source() -> str:
    """The tkinter stand-in as module source (windows end the process with exit code 3)."""
    return _STANDIN % {"code": WINDOW_EXIT}


def kill_tree(pid: int) -> None:
    """Kill the process *pid* and every descendant (children listed before the parent dies)."""
    import psutil
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=15)


def run_headless(script: Path, args: list[str], cwd: Path, timeout: float = 30.0,
                 python: str | None = None, window: str = "exit",
                 track_game: bool = False) -> subprocess.CompletedProcess:
    """Run *script* with *args* in *cwd* under the tkinter stand-in.

    *window* is "exit", "raise" or "noui"; *track_game* records the cpu_move instance (see the
    module doc). Returns the CompletedProcess (text mode) with a `game` attribute. A timeout
    kills the whole process tree and is reported as returncode 124 with `HEADLESS: timed out`
    appended to stderr; it never raises for the child's own failures."""
    cwd = Path(cwd)
    report_dir = Path(tempfile.mkdtemp(prefix="_s1_game_", dir=str(cwd.resolve().parent))) if track_game else None
    report = str(report_dir / "game.json") if report_dir else "-"
    cmd = [python or sys.executable, "-c", refusal_source() + _RUNNER, report, str(script), *args]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", S1_HEADLESS_WINDOW=window)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                env=env, creationflags=flags)
        try:
            out, err = proc.communicate(timeout=timeout)
            result = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid)
            out, err = proc.communicate()
            result = subprocess.CompletedProcess(cmd, 124, _text(out), _text(err) + "\nHEADLESS: timed out\n")
        game = None
        if report_dir and (report_dir / "game.json").is_file():
            try:
                game = json.loads((report_dir / "game.json").read_text(encoding="utf-8"))
            except ValueError:
                game = None
        result.game = game  # type: ignore[attr-defined]
        return result
    finally:
        if report_dir:
            shutil.rmtree(report_dir, ignore_errors=True)


def _text(data: object) -> str:
    """Captured output as text, whether the timeout handed back str, bytes or None."""
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return data if isinstance(data, str) else ""


def main(argv: list[str] | None = None) -> int:
    """`python _headless.py <script> [args...]`: run it under the stand-in and pass its output
    and exit code through."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("usage: _headless.py <script> [args...]", file=sys.stderr)
        return 2
    script = Path(argv[0]).resolve()
    r = run_headless(script, argv[1:], cwd=Path.cwd(), timeout=120)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
