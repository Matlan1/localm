# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a Python program headless, for scenario checks: tkinter windows refused or kept unseen.

`run_headless(script, args, window=...)` starts a child interpreter that runs *script* with one of
two tkinter set-ups.

The stand-in (window="exit", the default, and "noui"): a stand-in `tkinter` package replaces the
real one. Importing tkinter and its submodules works (`from tkinter import *` and `from tkinter
import messagebox` included), the constants of the real tkinter source (`tk.END`, `tk.N`, ...)
are the real strings and numbers, any other name in it is a stand-in object that accepts every
call, attribute, item access and arithmetic, and a class may derive from one (`class
App(tk.Frame)`). Creating a window (`Tk()`, `Toplevel()`) writes `HEADLESS: a window was opened`
to stderr and ends the process at once with exit code 3 (`os._exit`, so no `except` in the
program can catch it); with window="noui" any call of a tkinter object (a widget, a variable, a
message box) does the same, since real tkinter builds a default root for it. Setting
`tkinter._s1_strict[0] = True` makes every later use of a stand-in object raise
`RuntimeError("tkinter used")`.

The real tkinter (window="gui" and "probe"): the program runs on the real tkinter, so every
attribute, item access, `isinstance`, Tcl call and error is the real one, and no window is ever
shown: every `Tk()` and `Toplevel()` is withdrawn as it is made, and in every Tcl interpreter the
`wm` command ignores `deiconify`, `iconify` and a state change (from Python, from Tcl code such as
`tk::PlaceWindow`, or as an abbreviation), so a withdrawn window stays withdrawn; `wait_visibility`, `wait_variable`, `grab_set` and `focus_force`
return at once, and the dialogs that would block (messagebox, filedialog, colorchooser and
`tkinter.dialog`) answer None at once without a window. When no window can be made (no display),
the child writes `HEADLESS: real tkinter cannot start here: <error>` and exits with code 6.
  window="gui"     the program builds its windows; reaching the event loop (`mainloop()`,
                   `update()` or `wait_window()` on any widget, `tkinter.mainloop()`) ends it with
                   `HEADLESS: a window was opened` and exit code 3 when a widget is placed (pack,
                   grid or place) on a window that is not a simpledialog `Dialog`, else with
                   `HEADLESS: the event loop was reached with no widget placed on any window` and
                   exit code 5. A dialog that asks the user (a messagebox call other than an
                   `ok` box, a file or colour dialog, a simpledialog `Dialog`) also ends it with
                   exit code 3, the program waiting for the user, when the program has made a
                   window of its own (not a temporary root), no exception is being handled, and
                   no exception was caught in the program's own code while that window had no
                   widget placed; else it answers None and the program goes on.
  window="probe"   nothing ends the program: the event loop calls return at once, so a probe can
                   build classes and call their methods one by one.

  track_game=True  the child records each call of a `cpu_move` defined in *script* whose
                   first argument is an instance of a class named `Game` (or derived from
                   one), not counting a call
                   made while another such call runs; when it exits normally it writes
                   {"calls", "instances", "outcome"} to a report file the program is not told
                   about (outcome: "X", "O", "DRAW" or None, from `winner()` / `is_draw()` of
                   the last such instance); the result's `game` attribute holds that dict, or
                   None when no report was written.
The child and every process it starts run in one group (a job object on Windows, a process group
elsewhere): a timeout kills the whole group, and anything of it still running when
`run_headless` returns is killed then. The report file lives in a temporary folder beside *cwd*,
removed before `run_headless` returns.

`refusal_source()` is the stand-in as a module body, for a `sitecustomize.py` that refuses
windows in every Python process started with its folder on PYTHONPATH; the real-tkinter set-up
takes the stand-in out again. `real_tk_available()` says whether the real tkinter can make a
window here.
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
EMPTY_EXIT = 5
NO_DISPLAY_EXIT = 6
WINDOW_LINE = "HEADLESS: a window was opened"
EMPTY_LINE = "HEADLESS: the event loop was reached with no widget placed on any window"
NO_DISPLAY_LINE = "HEADLESS: real tkinter cannot start here"

_STANDIN = r'''
import ast as _s1_ast, importlib.abc, importlib.machinery, os, sys, sysconfig, types

_S1_STRICT = [False]
_S1_WINDOW = os.environ.get("S1_HEADLESS_WINDOW", "exit")

def _s1_window(*a, **k):
    sys.stderr.write("HEADLESS: a window was opened\n")
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(%(code)d)

def _s1_check():
    if _S1_STRICT[0]:
        raise RuntimeError("tkinter used")

def _s1_attr(name):
    if name.startswith("__"):
        raise AttributeError(name)
    _s1_check()
    return _Any()

class _Base:
    def __init__(self, *a, **k): pass
    def __getattr__(self, name): return _s1_attr(name)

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
    def __mro_entries__(self, bases): return (_Base,)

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

class _Window(_Base):
    def __init__(self, *a, **k):
        _s1_window()

_Base.__module__ = _Window.__module__ = "tkinter"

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

_S1_SUBMODULES = ("colorchooser", "commondialog", "constants", "dialog", "dnd", "filedialog", "font",
                  "messagebox", "scrolledtext", "simpledialog", "tix", "ttk")

def _s1_module_attr(mod):
    def attr(name):
        if mod == "tkinter" and name in _S1_SUBMODULES:
            import importlib
            return importlib.import_module("tkinter." + name)
        return _s1_attr(name)
    return attr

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
    m.Tk = m.Toplevel = _Window
    m.TclError = type("TclError", (Exception,), {})
    m._s1_strict = _S1_STRICT
    m.__getattr__ = _s1_module_attr(name)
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

_REALTK = r'''
import os, sys
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_Finder"]
for _n in [n for n in sys.modules if n in ("tkinter", "_tkinter") or n.startswith("tkinter.")]:
    del sys.modules[_n]
import tkinter, tkinter.commondialog, tkinter.messagebox, tkinter.simpledialog
_S1_WINDOW = os.environ.get("S1_HEADLESS_WINDOW", "gui")
_S1_WINDOWS = []

def _s1_exit(code, line):
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(code)

_S1_WM = """
if {[info commands ::_s1_wm] eq ""} {
    rename ::wm ::_s1_wm
    proc ::wm {cmd args} {
        set n [string length $cmd]
        if {$n >= 2 && ([string first $cmd deiconify] == 0 || [string first $cmd iconify] == 0)} {
            return
        }
        if {$n >= 4 && [string first $cmd state] == 0 && [llength $args] > 1} {
            return
        }
        return [uplevel 1 [list ::_s1_wm $cmd {*}$args]]
    }
}
"""

_S1_SCRIPT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else ""
_S1_FAILED = [False]

def _s1_dialog(w):
    return isinstance(w, tkinter.simpledialog.Dialog)

def _s1_own(w):
    """True for a window the program made: not a simpledialog Dialog, not a temporary root."""
    return not _s1_dialog(w) and not getattr(w, "_temporary", False)

def _s1_made():
    for w in _S1_WINDOWS:
        try:
            if _s1_own(w) and w.winfo_exists():
                return True
        except tkinter.TclError:
            pass
    return False

def _s1_built():
    """True when a widget is placed (pack, grid or place) on a window the program made."""
    stack = [w for w in _S1_WINDOWS if _s1_own(w)]
    while stack:
        w = stack.pop()
        try:
            kids = w.winfo_children()
        except tkinter.TclError:
            continue
        for c in kids:
            if _s1_dialog(c):
                continue
            try:
                if c.winfo_manager() in ("pack", "grid", "place"):
                    return True
            except tkinter.TclError:
                continue
            stack.append(c)
    return False

def _s1_reach():
    if _s1_built():
        _s1_exit(%(code)d, "HEADLESS: a window was opened")
    _s1_exit(%(empty)d, "HEADLESS: the event loop was reached with no widget placed on any window")

def _s1_asks():
    """True when a dialog that asks the user counts as the event loop: gui mode, no exception
    being handled, the program made a window, and no exception was caught in the program while
    that window had no widget placed."""
    return _S1_WINDOW == "gui" and sys.exc_info()[1] is None and not _S1_FAILED[0] and _s1_made()

def _s1_waits():
    _s1_exit(%(code)d, "HEADLESS: a window was opened")

try:
    _s1_mon = sys.monitoring
    _s1_mon.use_tool_id(4, "s1-headless")
    def _s1_handled(code, offset, exc):
        if code.co_filename == _S1_SCRIPT and _s1_made() and not _s1_built():
            _S1_FAILED[0] = True
    _s1_mon.register_callback(4, _s1_mon.events.EXCEPTION_HANDLED, _s1_handled)
    _s1_mon.set_events(4, _s1_mon.events.EXCEPTION_HANDLED)
except (AttributeError, ValueError):
    pass

_s1_tk_init = tkinter.Tk.__init__
def _s1_tk(self, *a, **k):
    try:
        _s1_tk_init(self, *a, **k)
    except tkinter.TclError as exc:
        if "display" in str(exc).lower():
            _s1_exit(%(nodisplay)d, "HEADLESS: real tkinter cannot start here: %%s" %% exc)
        raise
    self.withdraw()
    self.tk.eval(_S1_WM)
    _S1_WINDOWS.append(self)
tkinter.Tk.__init__ = _s1_tk

_s1_top_init = tkinter.Toplevel.__init__
def _s1_top(self, *a, **k):
    _s1_top_init(self, *a, **k)
    self.withdraw()
    _S1_WINDOWS.append(self)
tkinter.Toplevel.__init__ = _s1_top

def _s1_none(self, *a, **k):
    return None
for _cls, _names in ((tkinter.Wm, ("deiconify", "wm_deiconify", "iconify", "wm_iconify")),
                     (tkinter.Misc, ("wait_visibility", "waitvar", "wait_variable", "grab_set",
                                     "grab_set_global", "focus_force"))):
    for _name in _names:
        setattr(_cls, _name, _s1_none)

_s1_state = tkinter.Wm.wm_state
def _s1_wm_state(self, newstate=None):
    return _s1_state(self) if newstate is None else None
tkinter.Wm.wm_state = tkinter.Wm.state = _s1_wm_state

def _s1_mainloop(self=None, n=0):
    if _S1_WINDOW == "gui":
        _s1_reach()
tkinter.Misc.mainloop = _s1_mainloop
tkinter.mainloop = lambda n=0: _s1_mainloop()

_s1_update = tkinter.Misc.update
def _s1_upd(self):
    if _S1_WINDOW == "gui":
        _s1_reach()
    return _s1_update(self)
tkinter.Misc.update = _s1_upd

def _s1_wait_window(self, window=None):
    if _S1_WINDOW != "gui":
        return
    if not _s1_dialog(window or self):
        _s1_reach()
    elif _s1_asks():
        _s1_waits()
tkinter.Misc.wait_window = tkinter.Misc.waitwindow = _s1_wait_window

def _s1_show(self, **options):
    kind = self.options.get("type") if isinstance(self, tkinter.messagebox.Message) else "ask"
    if kind not in (None, "ok") and _s1_asks():
        _s1_waits()
    return None
tkinter.commondialog.Dialog.show = _s1_show

import tkinter.dialog
def _s1_tk_dialog(self, master=None, cnf=None, **kw):
    self.num = kw.get("default", (cnf or {}).get("default", 0))
    if _s1_asks():
        _s1_waits()
tkinter.dialog.Dialog.__init__ = _s1_tk_dialog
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


def real_tk_source() -> str:
    """The real-tkinter prelude as module source (see the module doc, window "gui" and "probe")."""
    return _REALTK % {"code": WINDOW_EXIT, "empty": EMPTY_EXIT, "nodisplay": NO_DISPLAY_EXIT}


def real_tk_available(python: str | None = None) -> bool:
    """True when the real tkinter can make a window in a child of *python* (a display exists)."""
    probe = "import tkinter\nr = tkinter.Tk()\nr.withdraw()\nr.destroy()\n"
    r = subprocess.run([python or sys.executable, "-c", probe], capture_output=True, timeout=60,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return r.returncode == 0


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

    *window* is "exit", "noui", "gui" or "probe"; *track_game* records the Game cpu_move calls
    (see the module doc). Returns the CompletedProcess (text mode) with a `game` attribute. A
    timeout kills the whole process group and is reported as returncode 124 with `HEADLESS:
    timed out` appended to stderr; it never raises for the child's own failures. Raises
    OSError when the process group cannot be made (see `_Group`)."""
    cwd = Path(cwd)
    report_dir = Path(tempfile.mkdtemp(prefix="_s1_game_", dir=str(cwd.resolve().parent))) if track_game else None
    report = str(report_dir / "game.json") if report_dir else "-"
    if window not in ("exit", "noui", "gui", "probe"):
        raise ValueError(f"window must be exit, noui, gui or probe, not {window!r}")
    prelude = real_tk_source() if window in ("gui", "probe") else refusal_source()
    cmd = [python or sys.executable, "-c", prelude + _RUNNER, report, str(script), *args]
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
