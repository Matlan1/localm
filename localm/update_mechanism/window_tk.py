# SPDX-License-Identifier: AGPL-3.0-or-later
"""The small window an update shows while it runs for a server, whose console nobody
sees: the progress of the update and, when a file is held or a process does not end,
the question "Try again" or "Cancel". A program, run by :class:`.window.Window` as
``<python> -I -S window_tk.py [--back]`` (``--back``: a downgrade, headed as going back
to an earlier version); standard library only.

Each line on its standard input is one JSON object: ``{"say": text}`` adds a line of
progress, ``{"count": text}`` one that takes the place of the line counted last, ``{"ask": text, "closing": answer}`` shows *text* with the buttons Try again
and Cancel and prints ``again`` or ``cancel`` on its standard output, ``{"unask": text}``
takes the question back and adds *text* as progress, ``{"end": text}`` shows the outcome
and closes the window after :data:`END_S` seconds. ``{"stoppable": true}`` heads the window
as preparing and lets the person close it to stop the update, which it says with ``stop``;
``{"stoppable": false}`` ends that and is answered ``kept``. The end of its standard input
before the outcome closes it at once. The window cannot otherwise be closed while the update
runs; closing
it while it asks answers *closing* (``cancel`` when the message names none), and with
*closing* null the window stays and asks on. Its first line on standard output is
``shown``, or ``{"error": reason}`` when no window can be shown here; ``{"note": text}``
lines say what the window could not do.
"""

from __future__ import annotations

import importlib.util
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable


def _words():
    """``window.py`` beside this file, loaded by its path: the words both sides use."""
    spec = importlib.util.spec_from_file_location(
        "_localm_update_window", Path(__file__).with_name("window.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_w = _words()
END_S, AGAIN, CANCEL, SHOWN = _w.END_S, _w.AGAIN, _w.CANCEL, _w.SHOWN
UPDATING, GOING_BACK, BACK = _w.UPDATING, _w.GOING_BACK, _w.BACK
PREPARE = _w.PREPARE
STOP, KEPT = _w.STOP, _w.KEPT
#: The lines of progress the window keeps.
LINES = 200
TITLE = "LocaLM update"

#: The design tokens of the GUI (``localm/plugins/gui/static/style.css``: its CSS
#: variables of the dark ``:root`` and the ``[data-theme="light"]`` theme, the sizes of
#: ``#logo``, ``html, body``, ``.btn-primary`` and ``.btn-secondary``) that the window
#: uses; a test keeps them equal to that file.
THEMES = {
    "dark": {"bg": "#0e1014", "bg-raised": "#171c26", "border": "#2c3341",
             "text": "#dce2ec", "text-dim": "#98a2b4", "accent": "#5aa2fb",
             "yellow": "#d9a741"},
    "light": {"bg": "#f5f6f8", "bg-raised": "#ffffff", "border": "#d8dce4",
              "text": "#23272f", "text-dim": "#6b7280", "accent": "#2563eb",
              "yellow": "#a16207"},
}
#: ``--sans`` of the GUI, the families Tk can be given.
SANS = ("Inter", "Segoe UI")
#: Pixel sizes: ``#logo`` (weight 600), ``body``, ``.btn-primary``, ``.btn-secondary``.
SIZES = {"logo": 18, "body": 14.5, "primary": 14, "secondary": 13}
#: ``padding`` (vertical, horizontal) of ``.btn-primary`` and ``.btn-secondary``.
PADDING = {"primary": (10, 22), "secondary": (9, 16)}
#: The text of ``.btn-primary``.
ON_ACCENT = "#fff"
#: The token of the border of the Cancel button per theme: ``.btn-secondary``'s
#: ``--border``, and in the dark theme, where that border barely shows on ``--bg`` and Tk
#: has no hover, the border ``.btn-secondary:hover`` gets (``--text-dim``).
EDGE = {"dark": "text-dim", "light": "border"}
#: The key of Windows' own setting for the theme of apps.
_PERSONALIZE = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
_HIDDEN = 0x08000000  # CREATE_NO_WINDOW


# ------------------------------------------------------------------ the theme

def _windows_light() -> int:
    """``AppsUseLightTheme`` of the user (1 light, 0 dark), read only. Raises OSError,
    also on a system that is not Windows."""
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PERSONALIZE, 0, winreg.KEY_READ) as key:
            return int(winreg.QueryValueEx(key, "AppsUseLightTheme")[0])
    raise OSError("the theme of apps is a setting of Windows")


def _command(argv: list) -> str:
    """What *argv* prints; empty when it cannot run. Raises OSError."""
    done = subprocess.run(argv, capture_output=True, text=True, timeout=5,
                          stdin=subprocess.DEVNULL,
                          creationflags=_HIDDEN if sys.platform == "win32" else 0)
    return done.stdout.strip()


def _desktop_scheme() -> str:
    """The dark preference of the desktop on macOS (``AppleInterfaceStyle``) and on
    Linux (``GTK_THEME``, then GNOME's ``color-scheme``). Raises OSError."""
    import os
    if sys.platform == "darwin":
        return _command(["/usr/bin/defaults", "read", "-g", "AppleInterfaceStyle"])
    gtk = os.environ.get("GTK_THEME", "")
    if gtk:
        return gtk
    return _command(["/usr/bin/gsettings", "get", "org.gnome.desktop.interface",
                     "color-scheme"])


def theme(platform: str = sys.platform, windows_light: Callable[[], int] = _windows_light,
          desktop: Callable[[], str] = _desktop_scheme) -> str:
    """``dark`` or ``light``: the theme the user chose for apps (Windows) or the desktop's
    dark preference (macOS, Linux); ``light`` where none can be read."""
    try:
        if platform == "win32":
            return "dark" if windows_light() == 0 else "light"
        return "dark" if "dark" in desktop().lower() else "light"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "light"


def _family(tk_root) -> str:
    """The first family of :data:`SANS` this system has, else Tk's own."""
    from tkinter import font
    have = set(font.families(tk_root))
    return next((f for f in SANS if f in have), "TkDefaultFont")


def _px(size: float) -> int:
    """A pixel size for Tk, which takes pixels as a negative size."""
    return -round(size)


def _dark_title_bar(tk_root) -> None:
    """Ask Windows for the dark title bar (``DWMWA_USE_IMMERSIVE_DARK_MODE``). Only the
    look of the bar depends on it: where Windows refuses, the bar stays light."""
    if sys.platform != "win32":
        return
    import ctypes
    tk_root.update_idletasks()
    hwnd = ctypes.windll.user32.GetParent(tk_root.winfo_id())
    on = ctypes.c_int(1)
    ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))


# ------------------------------------------------------------------ the window

class UpdateWindow:
    """The widgets of the window in the Tk root *tk_root*, in the GUI's colours of
    *which* theme (:func:`theme` when None), headed *heading* (:data:`UPDATING`, or
    :data:`GOING_BACK` for a downgrade). *answer* gets ``again`` or ``cancel`` for each
    question; *closed* is called once the window is gone."""

    def __init__(self, tk_root, answer: Callable[[str], None],
                 closed: Callable[[], None] = lambda: None, which=None,
                 heading: str = UPDATING) -> None:
        import tkinter as tk
        self.root, self._answer, self._closed = tk_root, answer, closed
        self.asking = False
        #: What closing the window answers to the question it shows; None: nothing.
        self.closing: str | None = CANCEL
        self.ended = False
        self.stoppable = self.stopping = self.counting = False
        self.running = heading
        self.theme = which or theme()
        c = self.colours = THEMES[self.theme]
        family = _family(tk_root)
        tk_root.title(TITLE)
        tk_root.configure(bg=c["bg"])
        tk_root.minsize(560, 320)
        tk_root.protocol("WM_DELETE_WINDOW", self._close_pressed)
        if self.theme == "dark":
            try:
                _dark_title_bar(tk_root)
            except (OSError, AttributeError):   # an older Windows without the attribute
                pass
        bar = tk.Frame(tk_root, bg=c["bg-raised"], highlightthickness=0)
        bar.pack(fill="x")
        logo = tk.Frame(bar, bg=c["bg-raised"])
        logo.pack(side="left", padx=16, pady=(18, 14))
        weight = (family, _px(SIZES["logo"]), "bold")
        tk.Label(logo, text="LocaL", font=weight, fg=c["text"], bg=c["bg-raised"],
                 bd=0, padx=0).pack(side="left")
        tk.Label(logo, text="M", font=weight, fg=c["accent"], bg=c["bg-raised"],
                 bd=0, padx=0).pack(side="left")
        tk.Frame(tk_root, height=1, bg=c["border"]).pack(fill="x")
        body = (family, _px(SIZES["body"]))
        self.heading = tk.Label(tk_root, text=heading, anchor="w",
                                justify="left", font=(family, _px(SIZES["body"]), "bold"),
                                fg=c["text"], bg=c["bg"], wraplength=540)
        self.heading.pack(fill="x", padx=16, pady=(14, 6))
        self.text = tk.Text(tk_root, width=72, height=12, wrap="word", state="disabled",
                            relief="flat", borderwidth=0, highlightthickness=0,
                            font=(family, _px(SIZES["secondary"])), fg=c["text-dim"],
                            bg=c["bg"], padx=0, pady=0)
        self.text.pack(fill="both", expand=True, padx=16)
        self.hint = tk.Label(tk_root, text=_w.STOP_HINT, anchor="w", justify="left",
                             wraplength=540, font=(family, _px(SIZES["secondary"])),
                             fg=c["text"], bg=c["bg"])
        self.question = tk.Label(tk_root, text="", anchor="w", justify="left",
                                 wraplength=540, font=body, fg=c["yellow"], bg=c["bg"])
        self.buttons = tk.Frame(tk_root, bg=c["bg"])
        (py, px), (sy, sx) = PADDING["primary"], PADDING["secondary"]
        self.again = tk.Button(
            self.buttons, text="Try again", command=lambda: self._pressed(AGAIN),
            font=(family, _px(SIZES["primary"])), fg=ON_ACCENT, bg=c["accent"],
            activeforeground=ON_ACCENT, activebackground=c["accent"], relief="flat",
            bd=0, highlightthickness=0, padx=px, pady=py, cursor="hand2")
        # The 1 px border of .btn-secondary: the button inside a frame of that colour.
        edge = tk.Frame(self.buttons, bg=c[EDGE[self.theme]])
        self.cancel = tk.Button(
            edge, text="Cancel", command=lambda: self._pressed(CANCEL),
            font=(family, _px(SIZES["secondary"])), fg=c["text-dim"], bg=c["bg"],
            activeforeground=c["text"], activebackground=c["bg"], relief="flat", bd=0,
            highlightthickness=0, padx=sx, pady=sy, cursor="hand2")
        self.cancel.pack(padx=1, pady=1)
        edge.pack(side="right", padx=(8, 0))
        self.again.pack(side="right")

    def lines(self) -> list:
        """The lines of progress the window shows."""
        return [line for line in self.text.get("1.0", "end").split("\n") if line]

    def count(self, text: str) -> None:
        """Show *text* as the line that counts up: it takes the place of the last one."""
        if self.counting:
            self.text.configure(state="normal")
            self.text.delete("end-2l", "end-1l")
        self.say(text)
        self.counting = True

    def say(self, text: str) -> None:
        self.counting = False
        self.text.configure(state="normal")
        self.text.insert("end", text.rstrip("\n") + "\n")
        extra = int(self.text.index("end-1c").split(".")[0]) - 1 - LINES
        if extra > 0:
            self.text.delete("1.0", f"{extra + 1}.0")
        self.text.configure(state="disabled")
        self.text.see("end")

    def preparing(self) -> None:
        """Head the window as preparing."""
        back = self.running == GOING_BACK
        self.heading.configure(text=_w.PREPARING_BACK if back else _w.PREPARING)

    def stop_allowed(self, on: bool) -> None:
        """Head the window as preparing and let closing it stop the update (*on*), or
        head it as the update again and answer ``kept``."""
        self.stoppable = on and not self.stopping
        if self.stoppable:
            self.preparing()
            self.hint.pack(fill="x", padx=16, pady=(6, 12), side="bottom")
            return
        self.hint.pack_forget()
        if not on:
            if not self.stopping:
                self.heading.configure(text=self.running)
            self._answer(KEPT)

    def ask(self, text: str, closing: str | None = CANCEL) -> None:
        """Show *text* with the buttons; the answer goes to *answer*. Closing the window
        answers *closing*; with None it does nothing. A minimized window comes back for
        it."""
        self.asking = True
        self.closing = closing
        self.question.configure(text=text)
        self.question.pack(fill="x", padx=16, pady=(10, 8))
        self.buttons.pack(fill="x", padx=16, pady=(0, 16))
        if self.root.state() == "iconic":
            self.root.deiconify()
        self.root.lift()

    def _pressed(self, which: str) -> None:
        if not self.asking:
            return
        self.asking = False
        self.question.pack_forget()
        self.buttons.pack_forget()
        self._answer(which)

    def end(self, text: str, close_after_s: float = END_S) -> None:
        """Show the outcome *text* as the heading and close the window after
        *close_after_s* seconds; the lines of progress stay as they are."""
        if self.asking:
            self._pressed(CANCEL)
        self.hint.pack_forget()
        self.stoppable = False
        self.ended = True
        self.heading.configure(text=text)
        self.root.after(int(close_after_s * 1000), self.close)

    def unask(self, text: str) -> None:
        """Take the question back without an answer and add *text* as progress."""
        self.asking = False
        self.question.pack_forget()
        self.buttons.pack_forget()
        self.say(text)

    def _close_pressed(self) -> None:
        if self.asking:
            if self.closing is not None:
                self._pressed(self.closing)
        elif self.ended:
            self.close()
        elif self.stoppable:
            self.stoppable, self.stopping = False, True
            self.hint.pack_forget()
            self.heading.configure(text=_w.STOPPING)
            self._answer(STOP)

    def close(self) -> None:
        import tkinter as tk
        try:
            self.root.destroy()
        except tk.TclError:   # it was destroyed already
            pass
        self._closed()


#: The icon of the GUI, below the folder of an install or of a source tree.
ICON = ("localm", "plugins", "gui", "static", "icon-192.png")


def icon_file(here=None):
    """The icon of the GUI (:data:`ICON`) in the nearest folder above *here* (this file)
    that has it: the install this program updates
    (``<root>/.localm-update/<id>/applier/update_mechanism``) or the tree it is in. None
    when no folder above has it."""
    for folder in Path(here or __file__).resolve().parents:
        candidate = folder.joinpath(*ICON)
        if candidate.is_file():
            return candidate
    return None


def _icon(tk_root, here=None):
    """Put the icon of the GUI (:func:`icon_file`) on the window. Returns None, or why
    Tk's own icon stays."""
    import tkinter as tk
    path = icon_file(here)
    if path is None:
        return f"no {'/'.join(ICON)} above {Path(here or __file__).resolve().parent}"
    try:
        image = tk.PhotoImage(master=tk_root, file=str(path))
    except tk.TclError as e:
        return f"{path} cannot be read: {e}"
    tk_root.iconphoto(True, image)
    tk_root._localm_icon = image   # Tk drops an image nothing in Python holds
    return None


def main() -> int:
    """The program: see the module."""
    def out(text: str) -> None:
        try:
            print(text, flush=True)
        except (OSError, ValueError):
            pass

    try:
        import tkinter as tk
        tk_root = tk.Tk()
    except Exception as e:   # noqa: BLE001  (no tkinter, no display, a broken Tcl)
        out(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 1
    messages: queue.SimpleQueue = queue.SimpleQueue()

    def read() -> None:
        for line in sys.stdin:
            try:
                messages.put(json.loads(line))
            except (ValueError, RecursionError):
                continue
        messages.put(None)

    window = UpdateWindow(tk_root, out,
                          heading=GOING_BACK if BACK in sys.argv[1:] else UPDATING)
    if PREPARE in sys.argv[1:]:
        window.preparing()
    no_icon = _icon(tk_root)
    threading.Thread(target=read, daemon=True).start()
    out(SHOWN)
    if no_icon:
        out(json.dumps({"note": f"The update window shows Tk's icon: {no_icon}."}))

    def poll() -> None:
        while True:
            try:
                message = messages.get_nowait()
            except queue.Empty:
                break
            if message is None:
                # After the outcome the window closes itself (UpdateWindow.end).
                if not window.ended:
                    window.close()
                return
            if not isinstance(message, dict):
                continue
            if isinstance(message.get("say"), str):
                window.say(message["say"])
            elif isinstance(message.get("count"), str):
                window.count(message["count"])
            elif isinstance(message.get("ask"), str):
                closing = message.get("closing", CANCEL)
                window.ask(message["ask"], closing if closing in (AGAIN, CANCEL) else None)
            elif isinstance(message.get("stoppable"), bool):
                window.stop_allowed(message["stoppable"])
            elif isinstance(message.get("unask"), str):
                window.unask(message["unask"])
            elif isinstance(message.get("end"), str):
                window.end(message["end"])
        tk_root.after(100, poll)

    tk_root.after(100, poll)
    tk_root.mainloop()
    return 0



if __name__ == "__main__":
    sys.exit(main())
