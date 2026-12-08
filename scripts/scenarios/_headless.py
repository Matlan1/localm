# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a Python program with tkinter windows refused, for headless scenario checks.

`run_headless(script, args)` starts a child interpreter that installs a stand-in `tkinter`
package before running *script*: importing tkinter and its submodules works, but creating a
window (`Tk()`, `Toplevel()`) ends the child with exit code 3 and the line
`HEADLESS: a window was opened` on stderr. The child starts with no console window.
Run as `python _headless.py <script> [args...]` it does the same and passes the exit code through.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

WINDOW_EXIT = 3

_BOOTSTRAP = r'''
import importlib.abc, importlib.machinery, runpy, sys, types

class _Any:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Any()
    def __getattr__(self, name): return _Any()
    def __iter__(self): return iter(())
    def __bool__(self): return False
    def __int__(self): return 0
    def __mro_entries__(self, bases): return (object,)

class _Window:
    def __init__(self, *a, **k):
        sys.stderr.write("HEADLESS: a window was opened\n")
        sys.stderr.flush()
        raise SystemExit(%(code)d)

def _module(name):
    m = types.ModuleType(name)
    m.__path__ = []
    m.Tk = m.Toplevel = _Window
    m.TclError = type("TclError", (Exception,), {})
    m.__getattr__ = lambda attr: _Any()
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

sys.meta_path.insert(0, _Finder())
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
'''


def run_headless(script: Path, args: list[str], cwd: Path, timeout: float = 30.0,
                 python: str | None = None) -> subprocess.CompletedProcess:
    """Run *script* with *args* in *cwd* under the tkinter stand-in.

    Returns the CompletedProcess (text mode). A timeout is reported as returncode 124 with
    `HEADLESS: timed out` appended to stderr; it never raises for the child's own failures."""
    code = _BOOTSTRAP % {"code": WINDOW_EXIT}
    cmd = [python or sys.executable, "-c", code, str(script), *args]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, env=env, creationflags=flags,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(cmd, 124, _text(exc.stdout),
                                           _text(exc.stderr) + "\nHEADLESS: timed out\n")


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
