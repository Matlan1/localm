# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a Python program with tkinter windows refused, for headless scenario checks.

`run_headless(script, args)` starts a child interpreter that installs a stand-in `tkinter`
package before running *script*: importing tkinter and its submodules works, any other name
in it is a stand-in object that accepts every call, attribute and item access, but creating a
window (`Tk()`, `Toplevel()`) writes `HEADLESS: a window was opened` to stderr and ends the
process at once with exit code 3 (`os._exit`, so no `except` in the program can catch it).
With `window="raise"` it raises `SystemExit(3)` instead, for probes that call methods one by
one and must survive a dialog. Setting `tkinter._s1_strict[0] = True` makes every later use
of a stand-in object raise `RuntimeError("tkinter used")`. With `count_calls=<name>` the child
counts calls of functions with that name defined in *script* and writes
`HEADLESS: calls <name>=<n>` to stderr when it ends normally. The child starts with no
console window.

`refusal_source()` is the same stand-in as a module body, for a `sitecustomize.py` that
refuses windows in every Python process started with its folder on PYTHONPATH.
Run as `python _headless.py <script> [args...]` it runs the script under the stand-in and passes
its output and exit code through.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

WINDOW_EXIT = 3

_STANDIN = r'''
import importlib.abc, importlib.machinery, os, sys, types

_S1_STRICT = [False]
_S1_WINDOW_RAISE = os.environ.get("S1_HEADLESS_WINDOW") == "raise"

def _s1_check():
    if _S1_STRICT[0]:
        raise RuntimeError("tkinter used")

class _Any:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): _s1_check(); return _Any()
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
        sys.stderr.write("HEADLESS: a window was opened\n")
        sys.stderr.flush()
        if _S1_WINDOW_RAISE:
            raise SystemExit(%(code)d)
        sys.stdout.flush()
        os._exit(%(code)d)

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
import atexit, os, runpy, sys
script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
_count_name = os.environ.get("S1_HEADLESS_COUNT")
if _count_name:
    _calls = [0]
    def _prof(frame, event, arg):
        if event == "call" and frame.f_code.co_name == _count_name \
                and os.path.abspath(frame.f_code.co_filename) == script:
            _calls[0] += 1
    sys.setprofile(_prof)
    atexit.register(lambda: sys.stderr.write("HEADLESS: calls %s=%d\n" % (_count_name, _calls[0])))
runpy.run_path(script, run_name="__main__")
'''


def refusal_source() -> str:
    """The tkinter stand-in as module source (windows end the process with exit code 3)."""
    return _STANDIN % {"code": WINDOW_EXIT}


def run_headless(script: Path, args: list[str], cwd: Path, timeout: float = 30.0,
                 python: str | None = None, window: str = "exit",
                 count_calls: str | None = None) -> subprocess.CompletedProcess:
    """Run *script* with *args* in *cwd* under the tkinter stand-in.

    *window* is "exit" (a window ends the process, uncatchable) or "raise" (SystemExit(3)).
    *count_calls* names a function whose calls from *script* are counted (see the module doc).
    Returns the CompletedProcess (text mode). A timeout is reported as returncode 124 with
    `HEADLESS: timed out` appended to stderr; it never raises for the child's own failures."""
    code = refusal_source() + _RUNNER
    cmd = [python or sys.executable, "-c", code, str(script), *args]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    env["S1_HEADLESS_WINDOW"] = window
    env.pop("S1_HEADLESS_COUNT", None)
    if count_calls:
        env["S1_HEADLESS_COUNT"] = count_calls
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
