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

The real tkinter (window="gui"): the program runs on the real tkinter, so every attribute, item
access, `isinstance`, Tcl call and error is the real one, and nothing reaches the desktop. Every
Tcl interpreter that gets Tk (`Tk()`; `Tcl()` then `loadtk()`; `package require Tk` or `load`
of Tk, in it or in an interpreter made by `interp create`, a safe one too; Tk loaded into a
safe interpreter through its hidden `load`, as `safe::loadTk` does, is not covered) has its
main window withdrawn at once, and its Tcl commands are wrapped, so Python and Tcl code alike reach them (any unique
abbreviation of a subcommand or a state included):
  - `toplevel` withdraws each window it makes; `wm deiconify`, `wm iconify` and a `wm state`
    change keep the window withdrawn and only record the state the program asked for, and a
    state query answers it (`normal` for a window the program never changed); `wm manage`
    withdraws the frame it turns into a window;
  - `winfo width`, `height` and `geometry` of a widget that is not mapped answer at least its
    requested size, as the widget would get on a shown window;
  - posting a menu (`tk_popup`, a menu's `post` and `postcascade`) does nothing, and neither does
    tearing a menu off;
  - the dialogs (`tk_messageBox`, `tk_getOpenFile`, `tk_getSaveFile`, `tk_chooseDirectory`,
    `tk_chooseColor`, `tk_dialog`, `tk fontchooser show`) answer at once without a window, as a
    user who goes along would: a message box its default button or else yes / ok (cancel for
    retrycancel, ignore for abortretryignore), a file or colour dialog the empty answer of
    cancel; a simpledialog `Dialog` gets OK pressed, first with what its entry holds, then with
    "Player" typed and each short word of its prompt in turn (a number dialog: its minvalue, or
    1, and up), until it closes or 12 tries are spent; a `SimpleDialog` gets its default button;
  - `grab` set, `focus -force` and `bell` do nothing, `tk sysnotify` / `tk systray` show
    nothing, `tkwait visibility` returns at once, and the clipboard is the program's own
    (`clipboard get` and `selection get -selection CLIPBOARD` answer what it appended since its
    last `clipboard clear`);
  - `after idle` schedules its script as `after 0` (an idle script that schedules itself again
    would keep one turn of the event loop busy for ever), and `update idletasks` runs the ones
    still pending;
  - a Tcl background error (a Tcl callback that fails) is recorded as an error of the program.
`webbrowser.open*`, `os.startfile` and `winsound` do nothing either. When no window can be made
(no display), the child writes `HEADLESS: real tkinter cannot start here: <error>` and exits
with code 6.
  window="gui"     the program builds its windows until it hands control to the event loop.
                   A wait (`mainloop()`, `wait_window()` on a window that is not a simpledialog
                   `Dialog`, `wait_variable()`, `tkwait variable|window`, `vwait`) runs the
                   program's events and timers (one at a time, with the clock checked between
                   them) for one second from the first wait; a wait made from inside that second
                   returns at once, and a wait at whose end every main window is gone returns
                   and gives the next wait a second of its own. A plain `update()` runs the
                   pending events and returns, until one second after the first `update()`.
                   Then the program is decided:
                   with `HEADLESS: <error>` and exit code 1 when a callback raised (Python or
                   Tcl), or the program's own code caught a NameError, or an AttributeError on
                   a tkinter module or object or on an object of a class it defines whose
                   missing name is a near miss of a name the object has; else with
                   `HEADLESS: a window was opened` and exit code 3 when a window the program
                   means to show (one it has not withdrawn itself, not a dialog, not a menu)
                   has a widget placed on it (pack, grid, place or another manager); else with
                   `HEADLESS: no widget placed on any window: ...` and exit code 5. A dialog that
                   asks the user (a message box other than an `ok` one, a file, colour or font
                   dialog, a simpledialog) is decided the same way when such a window is
                   already built, the program waiting for the user; else it is answered and the
                   program goes on, and the 10th such answer ends it with exit code 5. Event
                   loops run in other ways (`tkapp.mainloop()`, `dooneevent()`) are not seen and
                   run until the timeout.

  track_game=True  the child records each call of a `cpu_move` defined in *script* whose
                   first argument is an instance of a class named `Game` (or derived from
                   one), not counting a call
                   made while another such call runs; when it exits normally it writes
                   {"calls", "instances", "outcome"} to a report file the program is not told
                   about (outcome: "X", "O", "DRAW" or None, from `winner()` / `is_draw()` of
                   the last such instance); the result's `game` attribute holds that dict, or
                   None when no report was written.
Every Python process the child starts gets the stand-in from a `sitecustomize.py` on its
PYTHONPATH, so its windows are refused too; one started with -I, -E or -S, or with an
environment without that PYTHONPATH entry, does not read it and is not covered. The child and every process it starts run in one group (a TreeRecord on Windows, a process group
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
import time
from pathlib import Path

WINDOW_EXIT = 3
EMPTY_EXIT = 5
NO_DISPLAY_EXIT = 6
WINDOW_LINE = "HEADLESS: a window was opened"
EMPTY_LINE = "HEADLESS: no widget placed on any window"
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
import os, sys, time
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_Finder"]
for _n in [n for n in sys.modules if n in ("tkinter", "_tkinter") or n.startswith("tkinter.")]:
    del sys.modules[_n]
import _tkinter, tkinter, tkinter.simpledialog
_S1_SCRIPT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else ""
_S1_APPS = []
_S1_DIALOGS = set()
_S1_ERRORS = []
_S1_ASKED = [0]
_S1_START = []
_S1_WAIT = []
_S1_PUMPING = [False]

def _s1_exit(code, line):
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(code)

_S1_TCL = """
if {[info commands ::_s1_wm] ne ""} return
namespace eval ::_s1 {variable state; array set state {}}
rename ::wm ::_s1_wm
set ::_s1::wmopts [::_s1::options ::_s1_wm {aspect attributes client colormapwindows command deiconify focusmodel forget frame geometry grid group iconbitmap iconify iconmask iconname iconphoto iconposition iconwindow manage maxsize minsize overrideredirect positionfrom protocol resizable sizefrom stackorder state title transient withdraw}]
proc ::wm {sub args} {
    set w [lindex $args 0]
    switch -- [::_s1::resolve $sub $::_s1::wmopts] {
        deiconify {::_s1_wm withdraw $w; set ::_s1::state($w) normal; return}
        iconify {::_s1_wm withdraw $w; set ::_s1::state($w) iconic; return}
        withdraw {set ::_s1::state($w) withdrawn}
        state {
            if {[llength $args] > 1} {
                set v [lindex $args 1]
                set m {}
                foreach s {normal iconic withdrawn zoomed} {if {$v ne "" && [string first $v $s] == 0} {lappend m $s}}
                if {[llength $m]} {
                    ::_s1_wm withdraw $w
                    if {[llength $m] == 1} {set ::_s1::state($w) [lindex $m 0]}
                    return
                }
            } elseif {[info exists ::_s1::state($w)]} {
                ::_s1_wm state $w
                return $::_s1::state($w)
            }
        }
        manage {
            set r [uplevel 1 [list ::_s1_wm $sub {*}$args]]
            ::_s1_wm withdraw $w
            if {![info exists ::_s1::state($w)]} {set ::_s1::state($w) normal}
            return $r
        }
    }
    return [uplevel 1 [list ::_s1_wm $sub {*}$args]]
}
rename ::toplevel ::_s1_toplevel
proc ::toplevel {w args} {
    set r [uplevel 1 [list ::_s1_toplevel $w {*}$args]]
    ::_s1_wm withdraw $r
    set ::_s1::state($r) normal
    return $r
}
rename ::menu ::_s1_menu
proc ::menu {w args} {
    set r [uplevel 1 [list ::_s1_menu $w {*}$args]]
    ::_s1::guardmenu $r
    return $r
}
proc ::_s1::guardmenu {w} {
    rename $w ::_s1::menu$w
    interp alias {} $w {} ::_s1::menucmd $w
    if {![info exists ::_s1::menuopts]} {
        set ::_s1::menuopts [::_s1::options ::_s1::menu$w {activate add cget clone configure delete entrycget entryconfigure index insert invoke post postcascade type unpost xposition yposition}]
    }
}
proc ::_s1::menucmd {w sub args} {
    set full [::_s1::resolve $sub $::_s1::menuopts]
    if {$full in {post postcascade}} return
    if {$full eq "invoke" && ![catch {::_s1::menu$w type [lindex $args 0]} t] && $t eq "tearoff"} return
    if {$full eq "clone" && [lindex $args 1] eq "tearoff"} return
    return [uplevel 1 [list ::_s1::menu$w $sub {*}$args]]
}
rename ::tk ::_s1_tk
set ::_s1::tkopts [::_s1::options ::_s1_tk {appname busy caret fontchooser inactive scaling useinputmethods windowingsystem}]
proc ::tk {sub args} {
    set full [::_s1::resolve $sub $::_s1::tkopts]
    if {$full eq "fontchooser" && [::_s1::resolve [lindex $args 0] {configure hide show}] eq "show"} {::_s1::asked ask; return}
    if {$full in {sysnotify systray}} return
    return [uplevel 1 [list ::_s1_tk $sub {*}$args]]
}
rename ::grab ::_s1_grab
proc ::grab {args} {
    set first [lindex $args 0]
    if {$first eq "-global" || [string index $first 0] eq "." || [::_s1::resolve $first {current release set status}] eq "set"} return
    return [uplevel 1 [list ::_s1_grab {*}$args]]
}
rename ::focus ::_s1_focus
proc ::focus {args} {
    if {[::_s1::resolve [lindex $args 0] {-displayof -force -lastfor}] eq "-force"} return
    return [uplevel 1 [list ::_s1_focus {*}$args]]
}
rename ::tkwait ::_s1_tkwait
proc ::tkwait {sub name} {
    if {[::_s1::resolve $sub {variable visibility window}] ne "visibility"} {::_s1::loop wait}
    return
}
rename ::vwait ::_s1_vwait
proc ::vwait {args} {::_s1::loop wait; return}
rename ::update ::_s1_update
proc ::update {args} {
    if {[llength $args] == 0} {::_s1::loop update; return}
    set r [uplevel 1 [list ::_s1_update {*}$args]]
    ::_s1::runidle
    return $r
}
proc ::bell {args} return
rename ::after ::_s1_after
set ::_s1::idle {}
proc ::after {args} {
    if {[llength $args] > 1 && ![string is integer -strict [lindex $args 0]]
            && [::_s1::resolve [lindex $args 0] {cancel idle info}] eq "idle"} {
        set id [uplevel 1 [list ::_s1_after 0 {*}[lrange $args 1 end]]]
        if {[llength $::_s1::idle] > 1000} {
            set pending [::_s1_after info]
            set ::_s1::idle [lmap i $::_s1::idle {if {$i in $pending} {set i} else continue}]
        }
        lappend ::_s1::idle $id
        return $id
    }
    return [uplevel 1 [list ::_s1_after {*}$args]]
}
proc ::_s1::runidle {} {
    set ids $::_s1::idle
    set ::_s1::idle {}
    foreach id $ids {
        if {[catch {::_s1_after info $id} info]} continue
        ::_s1_after cancel $id
        if {[catch {uplevel #0 [lindex $info 0]} msg]} {::_s1::tclerror $msg}
    }
}
rename ::clipboard ::_s1_clipboard
proc ::clipboard {sub args} {
    switch -- [::_s1::resolve $sub {append clear get}] {
        clear {set ::_s1::clip ""; return}
        append {append ::_s1::clip [lindex $args end]; return}
        get {
            if {[info exists ::_s1::clip]} {return $::_s1::clip}
            return -code error {CLIPBOARD selection doesn't exist or form "STRING" not defined}
        }
    }
    return [uplevel 1 [list ::_s1_clipboard $sub {*}$args]]
}
rename ::winfo ::_s1_winfo
set ::_s1::winfoopts [::_s1::options ::_s1_winfo {atom atomname cells children class colormapfull containing depth exists fpixels geometry height id interps ismapped manager name parent pathname pixels pointerx pointerxy pointery reqheight reqwidth rgb rootx rooty screen screencells screendepth screenheight screenmmheight screenmmwidth screenvisual screenwidth server toplevel viewable visual visualid visualsavailable vrootheight vrootwidth vrootx vrooty width x y}]
proc ::winfo {sub args} {
    set full [::_s1::resolve $sub $::_s1::winfoopts]
    if {$full in {width height geometry} && [llength $args] == 1 && ![::_s1_winfo ismapped [lindex $args 0]]} {
        set w [lindex $args 0]
        set rw [expr {max([::_s1_winfo reqwidth $w], [::_s1_winfo width $w])}]
        set rh [expr {max([::_s1_winfo reqheight $w], [::_s1_winfo height $w])}]
        switch -- $full {
            width {return $rw}
            height {return $rh}
            geometry {return "${rw}x${rh}+[::_s1_winfo x $w]+[::_s1_winfo y $w]"}
        }
    }
    return [uplevel 1 [list ::_s1_winfo $sub {*}$args]]
}
rename ::selection ::_s1_selection
proc ::selection {sub args} {
    set full [::_s1::resolve $sub {clear get handle own}]
    set i [lsearch -exact $args -selection]
    if {$i >= 0 && [lindex $args [expr {$i + 1}]] eq "CLIPBOARD" && $full in {clear get own}} {
        if {$full eq "get"} {return [::clipboard get]}
        return
    }
    return [uplevel 1 [list ::_s1_selection $sub {*}$args]]
}
interp bgerror {} ::_s1::bgerror
proc ::_s1::bgerror {msg opts} {::_s1::tclerror $msg}
proc ::_s1::tops {w} {
    set out {}
    foreach c [winfo children $w] {
        if {[winfo toplevel $c] eq $c} {lappend out $c}
        lappend out {*}[::_s1::tops $c]
    }
    return $out
}
proc ::_s1::built {skip} {
    foreach top [list . {*}[::_s1::tops .]] {
        if {$top in $skip || [winfo class $top] eq "Menu"} continue
        if {[info exists ::_s1::state($top)] && $::_s1::state($top) eq "withdrawn"} continue
        foreach c [winfo children $top] {
            if {[winfo toplevel $c] eq $top && [winfo manager $c] ni {{} wm menubar}} {return 1}
        }
    }
    return 0
}
"""

_S1_DIALOGS_TCL = """
proc ::tk_popup {args} return
proc ::tk_messageBox {args} {
    array set o {-type ok -default {}}
    catch {array set o $args}
    ::_s1::asked [expr {$o(-type) eq "ok" ? "tell" : "ask"}]
    if {$o(-default) ne ""} {return $o(-default)}
    switch -- $o(-type) {
        abortretryignore {return ignore}
        okcancel {return ok}
        retrycancel {return cancel}
        yesno - yesnocancel {return yes}
    }
    return ok
}
foreach ::_s1::c {tk_getOpenFile tk_getSaveFile tk_chooseDirectory tk_chooseColor} {
    proc ::$::_s1::c {args} {::_s1::asked ask; return ""}
}
proc ::tk_dialog {w title text bitmap default args} {::_s1::asked ask; return $default}
"""

_S1_WATCH = """
proc ::_s1::options {cmd fallback} {
    if {[catch {uplevel #0 [list {*}$cmd _s1_]} msg] && [regexp {must be (.*)$} $msg -> opts]} {
        return [string map {, {} { or } { }} $opts]
    }
    return $fallback
}
proc ::_s1::resolve {sub list} {
    if {$sub in $list} {return $sub}
    set m {}
    foreach x $list {if {$sub ne "" && [string first $sub $x] == 0} {lappend m $x}}
    if {[llength $m] == 1} {return [lindex $m 0]}
    return $sub
}
proc ::_s1::guard {} {
    if {[info commands ::wm] eq ""} return
    if {[info commands ::_s1_wm] eq ""} {
        ::wm withdraw .
        uplevel #0 {eval $::_s1::script}
        set ::_s1::state(.) normal
    }
    uplevel #0 {eval $::_s1::dialogs}
    ::_s1_after idle {uplevel #0 {eval $::_s1::dialogs}}
}
proc ::_s1::seed {child} {
    ::_s1_interp eval $child {namespace eval ::_s1 {}}
    ::_s1_interp alias $child ::_s1::asked {} ::_s1::asked
    ::_s1_interp alias $child ::_s1::loop {} ::_s1::loop
    ::_s1_interp alias $child ::_s1::tclerror {} ::_s1::tclerror
    ::_s1_interp eval $child [list set ::_s1::script $::_s1::script]
    ::_s1_interp eval $child [list set ::_s1::dialogs $::_s1::dialogs]
    ::_s1_interp eval $child [list set ::_s1::watch $::_s1::watch]
    ::_s1_interp eval $child {eval $::_s1::watch}
    ::_s1_interp eval $child ::_s1::guard
}
if {[info commands ::_s1_package] eq ""} {
    rename ::package ::_s1_package
    proc ::package {sub args} {
        set r [uplevel 1 [list ::_s1_package $sub {*}$args]]
        if {$sub eq "require" && "Tk" in $args} {::_s1::guard}
        return $r
    }
    if {[info commands ::load] ne ""} {
    rename ::load ::_s1_load
    proc ::load {args} {
        set r [uplevel 1 [list ::_s1_load {*}$args]]
        set pos {}
        set opts 1
        foreach a $args {
            if {$opts && $a eq "--"} {set opts 0; continue}
            if {$opts && [string index $a 0] eq "-"} continue
            set opts 0
            lappend pos $a
        }
        if {[llength $pos] >= 3} {::_s1_interp eval [lindex $pos 2] ::_s1::guard} else {::_s1::guard}
        return $r
    }
    }
    rename ::interp ::_s1_interp
    proc ::interp {sub args} {
        set r [uplevel 1 [list ::_s1_interp $sub {*}$args]]
        if {[::_s1::resolve $sub {alias aliases bgerror cancel children create debug delete eval exists expose hidden hide invokehidden issafe limit marktrusted recursionlimit share slaves target transfer}] eq "create"} {
            ::_s1::seed $r
        }
        return $r
    }
}
"""

def _s1_install(app):
    """Guard the Tcl interpreter *app*: its windows stay unseen (see the module doc)."""
    if app not in _S1_APPS:
        _S1_APPS.append(app)
        app.eval("namespace eval ::_s1 {}")
        app.createcommand("::_s1::asked", _s1_asked)
        app.createcommand("::_s1::loop", _s1_loop)
        app.createcommand("::_s1::tclerror", _s1_tclerror)
        app.call("set", "::_s1::script", _S1_TCL)
        app.call("set", "::_s1::dialogs", _S1_DIALOGS_TCL)
        app.call("set", "::_s1::watch", _S1_WATCH)
        app.eval(_S1_WATCH)
    if app.call("info", "commands", "::wm"):
        if not app.call("info", "commands", "::_s1_wm"):
            app.call("wm", "withdraw", ".")
            app.eval(_S1_TCL)
            app.call("set", "::_s1::state(.)", "normal")
        app.eval(_S1_DIALOGS_TCL)

_s1_create = _tkinter.create
def _s1_new(*a, **k):
    try:
        app = _s1_create(*a, **k)
    except _tkinter.TclError as exc:
        if "display" in str(exc).lower():
            _s1_exit(%(nodisplay)d, "HEADLESS: real tkinter cannot start here: %%s" %% exc)
        raise
    _s1_install(app)
    return app
_tkinter.create = _s1_new

_s1_loadtk = tkinter.Tk.loadtk
def _s1_loaded(self):
    _s1_loadtk(self)
    _s1_install(self.tk)
tkinter.Tk.loadtk = _s1_loaded

def _s1_built():
    """True when a window the program means to show (not withdrawn by it, not a dialog, not a
    menu) has a widget placed on it by a geometry manager."""
    skip = sorted(_S1_DIALOGS)
    for app in list(_S1_APPS):
        try:
            if int(app.call("::_s1::built", skip)):
                return True
        except _tkinter.TclError:
            continue
    return False

def _s1_alive():
    """True while some interpreter of the program still has its main window."""
    for app in list(_S1_APPS):
        try:
            if int(app.call("winfo", "exists", ".")):
                return True
        except _tkinter.TclError:
            continue
    return False

def _s1_decide():
    if _S1_ERRORS:
        _s1_exit(1, "HEADLESS: " + _S1_ERRORS[0])
    if _s1_built():
        _s1_exit(%(code)d, "HEADLESS: a window was opened")
    _s1_exit(%(empty)d, "HEADLESS: no widget placed on any window: the event loop was reached")

def _s1_pump(until, settle):
    """Run pending events and timers one at a time until *until* (time.monotonic()); without
    *settle*, stop as soon as none is pending."""
    flags = _tkinter.ALL_EVENTS | _tkinter.DONT_WAIT
    _S1_PUMPING[0] = True
    try:
        while time.monotonic() < until:
            busy = False
            for app in list(_S1_APPS):
                try:
                    busy = bool(app.dooneevent(flags))
                    break
                except _tkinter.TclError:
                    continue
            if not busy:
                if not settle:
                    return
                time.sleep(0.01)
    finally:
        _S1_PUMPING[0] = False

def _s1_loop(kind="wait"):
    """The program hands control to the event loop. A wait (mainloop and the like) runs the
    program's events and timers for one second from the first wait, with every window unseen,
    then decides the program; a wait made from inside that second returns at once, and a wait at
    whose end every main window is gone returns and the next wait gets a second of its own. A
    plain update() runs the pending events and returns until one second after the first
    update(); the next one decides the program."""
    now = time.monotonic()
    if _S1_PUMPING[0]:
        clock = _S1_WAIT or _S1_START
        if clock and now >= clock[0] + 1.0:
            _s1_decide()
        return
    if kind == "update":
        if not _S1_START:
            _S1_START.append(now)
        _s1_pump(now + 0.05, settle=False)
        if now >= _S1_START[0] + 1.0:
            _s1_decide()
        return
    if not _S1_WAIT:
        _S1_WAIT.append(now)
    _s1_pump(_S1_WAIT[0] + 1.0, settle=True)
    if not _s1_alive():
        _S1_WAIT.clear()
        return
    _s1_decide()

def _s1_tclerror(msg):
    if not _S1_ERRORS:
        _S1_ERRORS.append("a Tcl callback raised: %%s" %% msg)

_S1_ANSWERED = {}
def _s1_answer_for(window):
    """The text a user who goes along types into the simpledialog *window*: "Player" first, then
    each short word of its prompt in turn (a number dialog: its minvalue, or 1, and up), counted
    per prompt."""
    key = (type(window).__name__, str(getattr(window, "prompt", "")))
    n = _S1_ANSWERED.get(key, 0)
    _S1_ANSWERED[key] = n + 1
    if not isinstance(window, tkinter.simpledialog._QueryString):
        low = getattr(window, "minvalue", None)
        return str((int(low) if low is not None else 1) + n %% 9)
    import re
    words = ["Player"] + [w for w in re.findall(r"[A-Za-z0-9]+", str(getattr(window, "prompt", ""))) if len(w) <= 8]
    return words[n %% len(words)]

def _s1_asked(kind):
    """A dialog: one that asks the user, with a window of the program built, is the program
    waiting for the user; else it is answered as a user who goes along, and the program goes on."""
    if kind != "ask":
        return
    if _s1_built():
        _s1_decide()
    _S1_ASKED[0] += 1
    if _S1_ASKED[0] >= 10:
        _s1_exit(%(empty)d, "HEADLESS: no widget placed on any window: 10 dialogs asked the user first")

def _s1_main(self=None, n=0):
    _s1_loop("wait")
tkinter.Misc.mainloop = _s1_main
tkinter.mainloop = lambda n=0: _s1_loop("wait")

_s1_top_init = tkinter.Toplevel.__init__
def _s1_top(self, *a, **k):
    _s1_top_init(self, *a, **k)
    if isinstance(self, tkinter.simpledialog.Dialog):
        _S1_DIALOGS.add(self._w)
tkinter.Toplevel.__init__ = _s1_top

def _s1_wait_window(self, window=None):
    window = self if window is None else window
    if not isinstance(window, tkinter.simpledialog.Dialog):
        _s1_loop("wait")
        return
    _s1_asked("ask")
    entry = getattr(window, "entry", None)
    query = isinstance(window, tkinter.simpledialog._QueryDialog) and entry is not None
    for attempt in range(12):
        try:
            if not window.winfo_exists():
                break
        except tkinter.TclError:
            break
        if query and (attempt or not entry.get()):
            entry.delete(0, "end")
            entry.insert(0, _s1_answer_for(window))
        window.ok()
tkinter.Misc.wait_window = tkinter.Misc.waitwindow = _s1_wait_window

_s1_simple_init = tkinter.simpledialog.SimpleDialog.__init__
def _s1_simple(self, *a, **k):
    _s1_simple_init(self, *a, **k)
    _S1_DIALOGS.add(self.root._w)
tkinter.simpledialog.SimpleDialog.__init__ = _s1_simple
def _s1_go(self):
    _s1_asked("ask")
    self.num = self.default if self.default is not None else 0
    self.root.destroy()
    return self.num
tkinter.simpledialog.SimpleDialog.go = _s1_go

_s1_report_exception = tkinter.Misc._report_exception
def _s1_report(self):
    exc, val = sys.exc_info()[:2]
    if exc is not None and not issubclass(exc, SystemExit):
        _S1_ERRORS.append("a callback raised %%s: %%s" %% (exc.__name__, val))
    return _s1_report_exception(self)
tkinter.Misc._report_exception = _s1_report

def _s1_ours(exc):
    """True for an error in what the program builds: a NameError, or an AttributeError on a
    tkinter module or object or on an object of a class the program defines whose missing name
    is a near miss (difflib ratio 0.8) of a name the object has."""
    if isinstance(exc, NameError):
        return True
    if not isinstance(exc, AttributeError):
        return False
    obj = getattr(exc, "obj", None)
    mod = obj.__name__ if isinstance(obj, type(sys)) else str(type(obj).__module__)
    if not (mod.split(".")[0] in ("tkinter", "_tkinter", "__main__") or isinstance(obj, tkinter.Misc)):
        return False
    import difflib
    try:
        names = dir(obj)
    except Exception:
        return True
    return bool(difflib.get_close_matches(str(getattr(exc, "name", "")), names, n=1, cutoff=0.8))

try:
    _s1_mon = sys.monitoring
    _s1_mon.use_tool_id(4, "s1-headless")
    def _s1_handled(code, offset, exc):
        if code.co_filename == _S1_SCRIPT and not _S1_ERRORS and _s1_ours(exc):
            _S1_ERRORS.append("the program caught %%s: %%s" %% (type(exc).__name__, exc))
    _s1_mon.register_callback(4, _s1_mon.events.EXCEPTION_HANDLED, _s1_handled)
    _s1_mon.set_events(4, _s1_mon.events.EXCEPTION_HANDLED)
except (AttributeError, ValueError):
    pass

import webbrowser
def _s1_no_browser(*a, **k):
    return False
webbrowser.open = webbrowser.open_new = webbrowser.open_new_tab = _s1_no_browser
if hasattr(os, "startfile"):
    def _s1_no_startfile(*a, **k):
        raise OSError("HEADLESS: os.startfile is not available here")
    os.startfile = _s1_no_startfile
try:
    import winsound
    for _n in ("Beep", "MessageBeep", "PlaySound"):
        setattr(winsound, _n, lambda *a, **k: None)
except ImportError:
    pass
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
    """The real-tkinter prelude as module source (see the module doc, window "gui")."""
    return _REALTK % {"code": WINDOW_EXIT, "empty": EMPTY_EXIT, "nodisplay": NO_DISPLAY_EXIT}


def real_tk_available(python: str | None = None) -> bool:
    """True when the real tkinter can make a window in a child of *python* (a display exists)."""
    probe = "import tkinter\nr = tkinter.Tk()\nr.withdraw()\nr.destroy()\n"
    r = subprocess.run([python or sys.executable, "-c", probe], capture_output=True, timeout=60,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return r.returncode == 0


def kill_tree(pid: int) -> list[str]:
    """Kill the process *pid* and every descendant (children listed before the parent dies).
    Returns `name(pid)` of each process the system refused to end (access denied), which may
    still be running; [] when every one ended or was already gone."""
    import psutil
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return []
    except psutil.AccessDenied:
        return [f"?({pid})"]
    refused = []
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            try:
                name = p.name()
            except psutil.Error:
                name = "?"
            refused.append(f"{name}({p.pid})")
    psutil.wait_procs(procs, timeout=15)
    return refused


def _group_members(pgid: int) -> list:
    """The psutil processes whose process group is *pgid* (POSIX only)."""
    import psutil
    out = []
    for p in psutil.process_iter():
        try:
            if os.getpgid(p.pid) == pgid:
                out.append(p)
        except (ProcessLookupError, PermissionError, psutil.Error):
            continue
    return out


def _wait_gone(procs: list, timeout: float) -> None:
    """Wait until every process of *procs* has exited or is a zombie, at most *timeout* seconds."""
    import psutil
    end = time.monotonic() + timeout
    left = list(procs)
    while left and time.monotonic() < end:
        still = []
        for p in left:
            try:
                if p.status() != psutil.STATUS_ZOMBIE:
                    still.append(p)
            except psutil.NoSuchProcess:
                continue
        left = still
        if left:
            time.sleep(0.02)


def tree_mark(env: dict | None) -> tuple[dict, str]:
    """(a copy of *env*, or of this process's environment when None, with a new variable that
    marks one run, the mark). Every process of the run inherits it unless it is started with an
    environment that drops it; give the mark to TreeRecord."""
    import secrets
    mark = f"S1_TREE_{secrets.token_hex(12).upper()}"
    out = dict(os.environ if env is None else env)
    out[mark] = "1"
    return out, mark


class TreeRecord:
    """Records every process below the direct child *pid* while it runs, so that what it leaves
    running can be ended (end). A thread samples the process table every `INTERVAL` seconds and
    records each process whose parent is *pid* or a recorded process started no later than it
    (its start time), repeated until a pass adds nothing: a process started detached is recorded
    while its parent is known, also after that parent has exited. With *mark* (from tree_mark,
    set in the child's environment), end also records every running process whose environment
    holds the mark, so a process whose parent ran for less than one sample is found too; one
    started with an environment that drops the mark, or whose environment cannot be read, is then
    found only through its parent. Records nothing when *pid* is not a child of this process;
    *started* (time.time() taken just before this process started *pid*) says the caller started
    it, so it is recorded also when it has already exited and its parent can no longer be read.
    Never ends pid 0 or 4, this process, one of its ancestors, or a console host (conhost.exe,
    which ends with its console's last process). `commands` maps each process recorded below
    *pid* through its parent to (its parent's pid, its command line, "" when it could not be
    read)."""

    INTERVAL = 0.05

    def __init__(self, pid: int, mark: str = "", started: float | None = None) -> None:
        import threading

        import psutil
        self._psutil = psutil
        self._seen: dict[int, float] = {}
        self.commands: dict[int, tuple[int | None, str]] = {}
        self._stop = threading.Event()
        self._keep = {0, 4, os.getpid()}
        self._mark = mark
        try:
            self._keep |= {a.pid for a in psutil.Process().parents()}
        except psutil.Error:
            pass
        if pid not in self._keep:
            try:
                root = psutil.Process(pid)
                if started is not None or root.ppid() == os.getpid():
                    self._seen[pid] = root.create_time()
            except psutil.Error:
                if started is not None:
                    self._seen[pid] = started
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _adopt(self) -> None:
        """Record every running process whose parent is recorded and started no later than it,
        until a pass over the process table adds nothing."""
        while True:
            added = False
            for p in self._psutil.process_iter(["pid", "ppid", "create_time"]):
                info = p.info
                pid, parent, made = info.get("pid"), info.get("ppid"), info.get("create_time")
                if pid is None or pid in self._seen or pid in self._keep or parent not in self._seen or made is None:
                    continue
                if made >= self._seen[parent]:
                    self._seen[pid] = made
                    try:
                        line = " ".join(p.cmdline())
                    except self._psutil.Error:
                        line = ""
                    self.commands[pid] = (parent, line)
                    added = True
            if not added:
                return

    def _marked(self) -> None:
        """Record every running process whose environment holds the mark."""
        if not self._mark or not self._seen:
            return
        for p in self._psutil.process_iter(["pid", "create_time"]):
            pid, made = p.info.get("pid"), p.info.get("create_time")
            if pid is None or pid in self._seen or pid in self._keep or made is None:
                continue
            try:
                if p.environ().get(self._mark) == "1":
                    self._seen[pid] = made
                    self.commands[pid] = (p.ppid(), " ".join(p.cmdline()))
            except self._psutil.Error:
                continue

    def _sample(self) -> None:
        while self._seen and not self._stop.is_set():
            try:
                self._adopt()
            except self._psutil.Error:
                pass
            self._stop.wait(self.INTERVAL)

    def end(self) -> list[str]:
        """Stop sampling, record once more, and end every recorded process still running (the
        same process: its start time matches) with its descendants; return their `name(pid)`, a
        process the system refused to end as `name(pid) NOT ENDED: access denied`."""
        self._stop.set()
        self._thread.join(timeout=5)
        try:
            self._adopt()
            self._marked()
            self._adopt()
        except self._psutil.Error:
            pass
        ended = []
        for pid, made in list(self._seen.items()):
            if pid in self._keep:
                continue
            try:
                p = self._psutil.Process(pid)
                if p.create_time() != made or not p.is_running():
                    continue
                name = p.name()
            except self._psutil.Error:
                continue
            if name.lower() == "conhost.exe":
                continue
            refused = kill_tree(pid)
            ended += [f"{r} NOT ENDED: access denied" for r in refused]
            if not any(r.endswith(f"({pid})") for r in refused):
                ended.append(f"{name}({pid})")
        return ended


class _Group:
    """A child process started with every process it starts kept in one group: on Windows a
    TreeRecord of it, elsewhere a new session whose process group is killed."""

    def __init__(self, cmd: list[str], **popen: object) -> None:
        self._record: TreeRecord | None = None
        if os.name != "nt":
            self.proc = subprocess.Popen(cmd, start_new_session=True, **popen)  # type: ignore[call-overload]
            return
        env, mark = tree_mark(popen.pop("env", None))  # type: ignore[arg-type]
        started = time.time()
        self.proc = subprocess.Popen(cmd, env=env, **popen)  # type: ignore[call-overload]
        self._record = TreeRecord(self.proc.pid, mark, started)

    def kill(self) -> None:
        """Kill every process of the group and wait (at most 15 s on POSIX) until each one has
        exited or is a zombie."""
        if self._record is not None:
            self._record.end()
        elif os.name != "nt":
            import signal
            members = _group_members(self.proc.pid)
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            _wait_gone(members, 15.0)
        kill_tree(self.proc.pid)

    def close(self) -> None:
        """Kill whatever of the group still runs."""
        self.kill()


def run_headless(script: Path, args: list[str], cwd: Path, timeout: float = 30.0,
                 python: str | None = None, window: str = "exit",
                 track_game: bool = False) -> subprocess.CompletedProcess:
    """Run *script* with *args* in *cwd* under the tkinter stand-in.

    *window* is "exit", "noui" or "gui"; *track_game* records the Game cpu_move calls
    (see the module doc). Returns the CompletedProcess (text mode) with a `game` attribute. A
    timeout kills the whole process group and is reported as returncode 124 with `HEADLESS:
    timed out` appended to stderr; it never raises for the child's own failures. Raises
    OSError when the child cannot be started."""
    cwd = Path(cwd)
    report_dir = Path(tempfile.mkdtemp(prefix="_s1_game_", dir=str(cwd.resolve().parent)))
    report = str(report_dir / "game.json") if track_game else "-"
    (report_dir / "sitecustomize.py").write_text(refusal_source(), encoding="utf-8")
    if window not in ("exit", "noui", "gui"):
        raise ValueError(f"window must be exit, noui or gui, not {window!r}")
    prelude = real_tk_source() if window == "gui" else refusal_source()
    cmd = [python or sys.executable, "-c", prelude + _RUNNER, report, str(script), *args]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", S1_HEADLESS_WINDOW=window)
    env["PYTHONPATH"] = os.pathsep.join([str(report_dir), *filter(None, [os.environ.get("PYTHONPATH")])])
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
        if track_game and (report_dir / "game.json").is_file():
            try:
                game = json.loads((report_dir / "game.json").read_text(encoding="utf-8"))
            except ValueError:
                game = None
        result.game = game  # type: ignore[attr-defined]
        return result
    finally:
        if group is not None:
            group.close()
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
