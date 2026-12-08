# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a Python program with tkinter windows refused, for headless scenario checks.

`run_headless(script, args)` starts a child interpreter that installs a stand-in `tkinter`
package before running *script*: importing tkinter and its submodules works (`from tkinter
import *` and `from tkinter import messagebox` included), the constants of the real tkinter source (`tk.END`, `tk.N`, ...) are the
real strings and numbers, any other name in it is a stand-in object that accepts every call,
attribute, item access and arithmetic, and a class may derive from one (`class App(tk.Frame)`):
such a class has the attributes of the real class it names and that class's bases (read from
the real tkinter sources) and raises AttributeError for any other it does not set itself, unless
a real base defines `__getattr__` (as `Tk` does).
Creating a window (`Tk()`, `Toplevel()`) writes `HEADLESS: a window was opened` to stderr and
ends the process at once with exit code 3 (`os._exit`, so no `except` in the program can catch
it).

Options:
  window="raise"   a window raises `SystemExit(3)` instead, for probes that call methods one
                   by one and must survive a dialog;
  window="noui"    any call of a tkinter object (a widget, a variable, a message box) counts
                   as opening a window, since real tkinter builds a default root for it;
  window="gui"     `Tk()` and `Toplevel()` return a stand-in window the program builds its
                   widgets on; the window counts as opened (message, exit code 3) only when the
                   program reaches its event loop (`mainloop()`, `update()` or `wait_window()`
                   on any tkinter object, `tkinter.mainloop()`, or a dialog that asks the user
                   (any simpledialog, messagebox, filedialog or colorchooser call whose name does
                   not start with `show`, or a simpledialog `Dialog`) while no exception is being
                   handled);
  track_game=True  the child records each call of a `cpu_move` defined in *script* whose
                   first argument is an instance of a class named `Game` (or derived from
                   one), not counting a call
                   made while another such call runs; when it exits normally it writes
                   {"calls", "instances", "outcome"} to a report file the program is not told
                   about (outcome: "X", "O", "DRAW" or None, from `winner()` / `is_draw()` of
                   the last such instance); the result's `game` attribute holds that dict, or
                   None when no report was written.
Setting `tkinter._s1_strict[0] = True` makes every later use of a stand-in object raise
`RuntimeError("tkinter used")`. The child and every process it starts run in one group (a job
object on Windows, a process group elsewhere): a timeout kills the whole group, and anything
of it still running when `run_headless` returns is killed then. The report file lives in a
temporary folder beside *cwd*, removed before `run_headless` returns.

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
from typing import Any

WINDOW_EXIT = 3

_STANDIN = r'''
import ast as _s1_ast, importlib.abc, importlib.machinery, os, sys, sysconfig, types

_S1_STRICT = [False]
_S1_WINDOW = os.environ.get("S1_HEADLESS_WINDOW", "exit")
_S1_LOOP = ("mainloop", "update", "wait_window")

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

def _s1_loop(*a, **k):
    _s1_check()
    _s1_window()

def _s1_attr(name):
    if name.startswith("__"):
        raise AttributeError(name)
    _s1_check()
    if _S1_WINDOW == "gui" and name in _S1_LOOP:
        return _s1_loop
    return _Any()

def _s1_source(name):
    """The parsed source of the real module *name* (None when it is not there)."""
    base = os.path.join(sysconfig.get_paths()["stdlib"], *name.split("."))
    for path in (base + ".py", os.path.join(base, "__init__.py")):
        try:
            with open(path, encoding="utf-8") as fh:
                return _s1_ast.parse(fh.read())
        except (OSError, SyntaxError, ValueError):
            continue
    return None

_S1_MODULES = ("tkinter", "tkinter.ttk", "tkinter.simpledialog", "tkinter.scrolledtext", "tkinter.font",
               "tkinter.commondialog", "tkinter.dialog", "tkinter.filedialog", "tkinter.colorchooser",
               "tkinter.messagebox")
_S1_TABLE = []

def _s1_dotted(node):
    if isinstance(node, _s1_ast.Name):
        return node.id
    if isinstance(node, _s1_ast.Attribute):
        head = _s1_dotted(node.value)
        return head + "." + node.attr if head else None
    return None

def _s1_table():
    """{(module, class): (base names, own attribute names, defines __getattr__)} for every
    top-level class of the real tkinter modules; own names are its methods and class
    attributes and every `self.<name> = ...` inside it."""
    if not _S1_TABLE:
        table = {}
        for mod in _S1_MODULES:
            tree = _s1_source(mod)
            for node in (tree.body if tree is not None else ()):
                if not isinstance(node, _s1_ast.ClassDef):
                    continue
                own = set()
                for item in node.body:
                    if isinstance(item, (_s1_ast.FunctionDef, _s1_ast.AsyncFunctionDef, _s1_ast.ClassDef)):
                        own.add(item.name)
                    elif isinstance(item, _s1_ast.Assign):
                        own.update(t.id for t in item.targets if isinstance(t, _s1_ast.Name))
                    elif isinstance(item, _s1_ast.AnnAssign) and isinstance(item.target, _s1_ast.Name):
                        own.add(item.target.id)
                for sub in _s1_ast.walk(node):
                    if (isinstance(sub, _s1_ast.Attribute) and isinstance(sub.ctx, _s1_ast.Store)
                            and isinstance(sub.value, _s1_ast.Name) and sub.value.id == "self"):
                        own.add(sub.attr)
                table[(mod, node.name)] = ([_s1_dotted(b) for b in node.bases], own, "__getattr__" in own)
        _S1_TABLE.append(table)
    return _S1_TABLE[0]

def _s1_known(mod, name):
    """The attribute names of the real class *mod*.*name* and all its bases, or None (any name
    allowed) when it or a base is not in the sources or one of them defines __getattr__."""
    table = _s1_table()
    out, todo, seen = set(), [(mod, name)], set()
    while todo:
        key = todo.pop()
        if key in seen or key[1] == "object":
            continue
        seen.add(key)
        entry = table.get(key)
        if entry is None or entry[2]:
            return None
        bases, own, _dyn = entry
        out |= own
        for b in bases:
            if b is None:
                return None
            parts = b.split(".")
            if len(parts) == 1:
                todo.append((key[0], b) if (key[0], b) in table else ("tkinter", b))
            else:
                where = ".".join(parts[:-1])
                todo.append((where if where.startswith("tkinter") else "tkinter." + where, parts[-1]))
    return out

class _Base:
    _s1_known = None
    def __init__(self, *a, **k): pass
    def __getattr__(self, name):
        known = type(self)._s1_known
        if known is not None and not name.startswith("__") and name not in known:
            raise AttributeError("%%r object has no attribute %%r" %% (type(self).__name__, name))
        return _s1_attr(name)

class _Any:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k):
        _s1_check()
        if _S1_WINDOW == "noui":
            _s1_window()
        return _Any()
    def __getattr__(self, name): return _s1_attr(name)
    def __iter__(self): _s1_check(); return iter(())
    def __getitem__(self, key): _s1_check(); return _Any()
    def __setitem__(self, key, value): _s1_check()
    def __str__(self): return ""
    def __bool__(self): return False
    def __int__(self): return 0
    def __index__(self): return 0
    def __float__(self): return 0.0
    def __len__(self): return 0
    def __contains__(self, item): return False
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __mro_entries__(self, bases):
        q = self.__dict__.get("_s1_q")
        return (_s1_class(q[0], q[1]) if q else _Base,)

def _s1_op(self, *a):
    _s1_check()
    return _Any()

def _s1_false(self, other):
    _s1_check()
    return False

for _n in ("add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "floordiv",
           "rfloordiv", "mod", "rmod", "pow", "rpow", "neg", "pos", "abs", "and", "rand", "or", "ror"):
    setattr(_Any, "__%%s__" %% _n, _s1_op)
for _n in ("lt", "le", "gt", "ge"):
    setattr(_Any, "__%%s__" %% _n, _s1_false)

def _s1_asks():
    """True when a dialog shown now counts as reaching the event loop: gui mode, and no
    exception is being handled."""
    return _S1_WINDOW == "gui" and sys.exc_info()[1] is None

class _Window(_Base):
    def __init__(self, *a, **k):
        if _S1_WINDOW != "gui":
            _s1_window()

class _ModalBase(_Base):
    def __init__(self, *a, **k):
        if _s1_asks():
            _s1_loop()

class _Modal(_Any):
    def __call__(self, *a, **k):
        if _s1_asks() and not self.__dict__.get("_s1_q", ("", ""))[1].startswith("show"):
            _s1_loop()
        return _Any.__call__(self, *a, **k)

_Base.__module__ = _Window.__module__ = _ModalBase.__module__ = "tkinter"
_S1_MODAL = ("tkinter.simpledialog", "tkinter.messagebox", "tkinter.filedialog", "tkinter.colorchooser",
             "tkinter.commondialog", "tkinter.dialog")
_S1_WAITS = {("tkinter.simpledialog", "Dialog"), ("tkinter.dialog", "Dialog")}
_S1_CLASSES = {}

def _s1_class(mod, name):
    """The stand-in base class for the real class *mod*.*name*: its attribute names are the real
    ones (see _s1_known); a dialog class that waits for its window counts as the event loop."""
    if (mod, name) not in _S1_CLASSES:
        parent = _ModalBase if (mod, name) in _S1_WAITS else (_Window if name in ("Tk", "Toplevel") else _Base)
        _S1_CLASSES[(mod, name)] = type(name, (parent,), {"_s1_known": _s1_known(mod, name), "__module__": mod})
    return _S1_CLASSES[(mod, name)]

def _s1_module_attr(mod):
    def attr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        if mod == "tkinter" and name in _S1_SUBMODULES:
            import importlib
            return importlib.import_module("tkinter." + name)
        _s1_check()
        if _S1_WINDOW == "gui" and name in _S1_LOOP:
            return _s1_loop
        obj = _Modal() if mod in _S1_MODAL else _Any()
        obj._s1_q = (mod, name)
        return obj
    return attr

def _s1_names(name):
    """(constants, public names) of the real module *name*, read from its source."""
    tree = _s1_source(name)
    consts, public, listed = {}, set(), None
    for node in (tree.body if tree is not None else []):
        if isinstance(node, (_s1_ast.ClassDef, _s1_ast.FunctionDef)):
            public.add(node.name)
        elif isinstance(node, _s1_ast.Assign):
            for t in node.targets:
                if not isinstance(t, _s1_ast.Name):
                    continue
                if t.id == "__all__":
                    try:
                        listed = [str(x) for x in _s1_ast.literal_eval(node.value)]
                    except (ValueError, TypeError, SyntaxError):
                        pass
                    continue
                public.add(t.id)
                if isinstance(node.value, _s1_ast.Constant) and isinstance(node.value.value, (str, int, float)):
                    consts[t.id] = node.value.value
    names = listed if listed is not None else [n for n in public if not n.startswith("_")]
    return consts, names

def _module(name):
    m = types.ModuleType(name)
    m.__path__ = []
    consts, names = _s1_names(name)
    if name == "tkinter":
        more, more_names = _s1_names("tkinter.constants")
        consts.update(more)
        names = sorted(set(names) | set(more_names) | {"TclError"})
    for k, v in consts.items():
        setattr(m, k, v)
    m.__all__ = [n for n in names if not n.startswith("_")]
    if name == "tkinter":
        m.Tk = _s1_class("tkinter", "Tk")
        m.Toplevel = _s1_class("tkinter", "Toplevel")
    m.TclError = type("TclError", (Exception,), {})
    m._s1_strict = _S1_STRICT
    m.__getattr__ = _s1_module_attr(name)
    return m

_S1_SUBMODULES = ("colorchooser", "commondialog", "constants", "dialog", "dnd", "filedialog", "font",
                  "messagebox", "scrolledtext", "simpledialog", "tix", "ttk")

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
    _active = []
    def _is_game(obj):
        return any(c.__name__ == "Game" for c in type(obj).__mro__)
    def _prof(frame, event, arg):
        code = frame.f_code
        if code.co_name != "cpu_move" or os.path.abspath(code.co_filename) != script:
            return
        if event == "call":
            me = frame.f_locals.get(code.co_varnames[0]) if code.co_argcount else None
            if _is_game(me):
                if not _active:
                    _seen.append(me)
                _active.append(frame)
        elif event == "return" and _active and _active[-1] is frame:
            _active.pop()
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


class _Group:
    """A child process started with every process it starts kept in one group: on Windows a job
    object whose processes all die when it is closed (the child starts suspended and runs once
    it is in the job), elsewhere a new session whose process group is killed.

    Raises OSError when the job object cannot be made or the child cannot join it (the child
    is killed first)."""

    def __init__(self, cmd: list[str], **popen: object) -> None:
        self._job = None
        self._k32: Any = None
        if os.name != "nt":
            self.proc = subprocess.Popen(cmd, start_new_session=True, **popen)  # type: ignore[call-overload]
            return
        import ctypes
        from ctypes import wintypes

        import psutil
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
        k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._k32 = k32

        class _Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", ctypes.c_ulonglong * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        flags = int(popen.pop("creationflags", 0) or 0) | 0x00000004  # CREATE_SUSPENDED
        self.proc = subprocess.Popen(cmd, creationflags=flags, **popen)  # type: ignore[call-overload]
        handle = None
        try:
            job = k32.CreateJobObjectW(None, None)
            if not job:
                raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
            self._job = job
            info = _Extended()
            info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
            handle = k32.OpenProcess(0x0100 | 0x0001, False, self.proc.pid)  # SET_QUOTA | TERMINATE
            if not handle or not k32.AssignProcessToJobObject(job, handle):
                raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
        except OSError:
            self.proc.kill()
            self.proc.wait()
            self.close()
            raise
        finally:
            if handle:
                k32.CloseHandle(handle)
        psutil.Process(self.proc.pid).resume()

    def kill(self) -> None:
        """Kill every process of the group."""
        if self._job is not None:
            self._k32.TerminateJobObject(self._job, 124)
        elif os.name != "nt":
            import signal
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        kill_tree(self.proc.pid)

    def close(self) -> None:
        """Kill whatever of the group still runs and release the group."""
        if self._job is not None:
            self._k32.CloseHandle(self._job)
            self._job = None
        elif os.name != "nt":
            self.kill()


def run_headless(script: Path, args: list[str], cwd: Path, timeout: float = 30.0,
                 python: str | None = None, window: str = "exit",
                 track_game: bool = False) -> subprocess.CompletedProcess:
    """Run *script* with *args* in *cwd* under the tkinter stand-in.

    *window* is "exit", "raise", "noui" or "gui"; *track_game* records the Game cpu_move calls
    (see the module doc). Returns the CompletedProcess (text mode) with a `game` attribute. A
    timeout kills the whole process group and is reported as returncode 124 with `HEADLESS:
    timed out` appended to stderr; it never raises for the child's own failures. Raises
    OSError when the process group cannot be made (see `_Group`)."""
    cwd = Path(cwd)
    report_dir = Path(tempfile.mkdtemp(prefix="_s1_game_", dir=str(cwd.resolve().parent))) if track_game else None
    report = str(report_dir / "game.json") if report_dir else "-"
    cmd = [python or sys.executable, "-c", refusal_source() + _RUNNER, report, str(script), *args]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", S1_HEADLESS_WINDOW=window)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    group = None
    try:
        group = _Group(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                       env=env, creationflags=flags)
        proc = group.proc
        try:
            out, err = proc.communicate(timeout=timeout)
            result = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
        except subprocess.TimeoutExpired:
            group.kill()
            out, err = proc.communicate(timeout=60)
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
        if group is not None:
            group.close()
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
