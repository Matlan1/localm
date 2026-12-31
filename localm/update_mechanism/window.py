# SPDX-License-Identifier: AGPL-3.0-or-later
"""The applier's side of the small update window (:mod:`.window_tk`, a program of its
own): :class:`Window` starts it and talks to it. Standard library only, so that the
program can load this file for the words both sides use."""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

#: The program that shows the window. It reads the words below from this file.
PROGRAM = Path(__file__).with_name("window_tk.py")
#: Seconds the program has to say whether it shows the window.
SHOW_S = 20.0
#: Seconds the outcome stays in the window before it closes itself.
END_S = 5.0
#: Seconds a question waits for its answer; then it is answered Cancel.
ASK_S = 30 * 60.0
#: What the program prints: the two answers to a question, that it shows the window, that
#: the person closed it to stop the update, and that it will not say so any more.
AGAIN, CANCEL, SHOWN, STOP, KEPT = "again", "cancel", "shown", "stop", "kept"
#: The heading of the window while files are replaced: by a newer version, or, with the
#: argument :data:`BACK` (a downgrade), by an earlier one.
UPDATING, GOING_BACK = "LocaLM is being updated.", "LocaLM is going back to an earlier version."
BACK = "--back"
#: The heading while the update is prepared, when it can still be stopped; the line that
#: says so; and the heading once the person stopped it.
PREPARING, PREPARING_BACK = ("LocaLM is preparing the update.",
                             "LocaLM is preparing to go back to an earlier version.")
STOP_HINT = ("You can close this window to stop the update. LocaLM then opens again as "
             "before.")
STOPPING = "Stopping the update..."
#: The outcome a window still open shows when the update stopped before its result.
UPDATE_ENDED, GOING_BACK_ENDED = ("The update of localm ended.",
                                  "Going back to the earlier version of localm ended.")
#: The argument with which the window opens headed as preparing.
PREPARE = "--preparing"

#: Of the lines an update says, the window shows these and the ones :meth:`Window.say`
#: words; every other line is in the update's log only.
_AS_IS = re.compile(r"(Replacing (?!the uv )|Checking that |Starting localm |Updating the |"
                    r"Restoring |Stopping the update|Fetching the PyTorch |Fetching the browser |"
                    r"Waiting until localm \S+ answers|The update to |localm \S+ is installed|"
                    r"localm could not be started|The .+ was not updated|Waiting for another install|Files in a linked|"
                    r"Waiting for another ComfyUI)")
_CLOSING = re.compile(r"(?:Waiting until|Ending what) localm (?P<version>\S+) "
                      r"(?:has stopped|left running|restarted into)")
_ENDING = re.compile(r"Ending (.+?)\.\.\.$")
_STUCK = re.compile(r"These (?:processes|servers) of localm did not")
_PACKAGES = re.compile(r"Fetching Python packages: (.+?)(?: and (\d+) more)? \.\.\.$")
_RUNTIME = re.compile(r"Fetching the (.+ runtime) \S+\.\.\.$")
_PERCENT = re.compile(r"\s*(\d+)%\s+\(([^)]*)\)$")
_COUNTED = re.compile(r"(?:Downloading .+|Converting): \d+%")
_STILL_RUNS = re.compile(r"these processes of localm\s+run and nobody agreed to end them: "
                         r"(?P<who>.+?)(?:\. Close them, then try again; cancel leaves localm "
                         r"(?P<old>\S+) as it is\.)?$")


def worded(text: str) -> str:
    """*text* as the window shows it: LocaLM by its name, no process numbers, no long-path
    prefix, and the processes still running said for a person."""
    def still(found) -> str:
        if found["old"] is None:
            return f"LocaLM is still open: {found['who']}"
        return (f"LocaLM is still open: {found['who']}. Close it, then press Try again. "
                f"Cancel leaves LocaLM {found['old']} as it is.")

    text = re.sub(r" \(pid \d+\)", "", text).replace("\\\\?\\", "")
    text = _STILL_RUNS.sub(still, text)
    return re.sub(r"(?<![\\/.\w-])localm(?![\\/\w-]|\.\w)", "LocaLM", text)


# ---------------------------------------------------------- the applier's side

class Window:
    """The window of one update, shown by the program :data:`PROGRAM` in its own
    process. Each method returns at once except :meth:`ask`, which waits for the
    user at most :data:`ASK_S` seconds. *say* is the update's log: what the window
    could not do, and that it is gone, are said there."""

    def __init__(self, proc: subprocess.Popen, say: Callable[[str], None]) -> None:
        self.proc, self._say = proc, say
        self.gone = False
        #: Set once the person closed the window to stop the update.
        self.stopped = threading.Event()
        self._kept = threading.Event()
        #: What the percentages of a runtime download belong to, and the last line sent.
        self._loading, self._last = "", ""
        #: The lines the program printed after ``shown``; None once its output ended.
        self._out: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._read, daemon=True).start()

    @classmethod
    def start(cls, say: Callable[[str], None], program=None, show_s: float = SHOW_S,
              back: bool = False, preparing: bool = False) -> Optional[Window]:
        """Start the window, headed :data:`GOING_BACK` with *back* (a downgrade), else
        :data:`UPDATING`, with *preparing* first as preparing; None, with the reason
        given to *say*, when it cannot be
        shown here (no display, no Tk), and the update then goes on without it."""
        program = Path(program or PROGRAM)
        flags: dict = ({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
                       if os.name == "nt" else {})
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", str(program), *([BACK] if back else []),
                 *([PREPARE] if preparing else [])],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                encoding="utf-8", errors="replace", **flags)
        except OSError as e:
            say(f"The update window cannot be shown ({e}); the update goes on without it.")
            return None
        assert proc.stdout is not None
        stdout = proc.stdout
        first: list = []
        reader = threading.Thread(target=lambda: first.append(stdout.readline()), daemon=True)
        reader.start()
        reader.join(show_s)
        said = first[0].strip() if first else ""
        if said == SHOWN:
            return cls(proc, say)
        try:
            why = str(json.loads(said).get("error"))
        except (ValueError, AttributeError, RecursionError):
            why = said or f"it did not open within {show_s:.0f} s"
        say(f"The update window cannot be shown ({why}); the update goes on without it.")
        _stop(proc)
        return None

    def _read(self) -> None:
        """Pass the program's answers on to :meth:`ask` and say its notes."""
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if line in (AGAIN, CANCEL):
                    self._out.put(line)
                    continue
                if line in (STOP, KEPT):
                    (self.stopped if line == STOP else self._kept).set()
                    continue
                try:
                    note = json.loads(line).get("note")
                except (ValueError, AttributeError, RecursionError):
                    note = None
                if isinstance(note, str):
                    self._say(note)
        except (OSError, ValueError):
            pass
        self._kept.set()
        self._out.put(None)

    def _lost(self, how: str) -> None:
        """Say that the window is gone, *how*, once, with the program's exit status."""
        if not self.gone:
            self.gone = True
            try:
                status = self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                status = None
            self._say(f"The update window {how} (exit status {status}); the update goes on "
                      f"without it.")

    def _send(self, message: dict) -> bool:
        if self.gone:
            return False
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()
            return True
        except (OSError, ValueError):
            self._lost("closed")
            return False

    def say(self, text: str) -> None:
        """Show what the line *text* of the update tells the person, if anything. A
        download is one line that counts up."""
        if found := _PERCENT.match(text):
            if self._loading:
                self._show(f"Downloading {self._loading}: {found[1]}% of {found[2]}", "count")
        elif found := _RUNTIME.match(text):
            self._loading = f"the {found[1]}"
            self._show(f"Downloading {self._loading}...", "count")
        elif _COUNTED.match(text):
            self._show(text, "count")
        elif found := _CLOSING.match(text):
            self._show(f"Closing localm {found['version']}...")
        elif found := _ENDING.match(text):
            self._show(f"Closing {found[1]}...")
        elif _STUCK.match(text):
            self._show("Closing localm...")
        elif found := _PACKAGES.match(text):
            number = found[1].count(", ") + 1 + int(found[2] or 0)
            self._show(f"Fetching {number} Python packages...")
        elif text.startswith("Fetching ComfyUI "):
            self._show("Fetching ComfyUI...")
        elif text.startswith("Installing ") and text.endswith(" again..."):
            self._show("Installing Python packages again...")
        elif _AS_IS.match(text):
            self._show(re.sub(r" \([0-9a-f]{12}\)", "", text))

    def note(self, text: str) -> None:
        """Show *text*, a note about the outcome, whatever it says."""
        self._show(text)

    def _show(self, text: str, how: str = "say") -> None:
        line = worded(text)
        if line != self._last:
            self._last = line
            self._send({how: line})

    def stoppable(self, on: bool, wait_s: float = 20.0) -> None:
        """Let closing the window stop the update (*on*), or end that. Ending it returns
        once the window said it, so that :attr:`stopped` then holds every close before
        it; one that does not say it within *wait_s* seconds is ended."""
        if self._send({"stoppable": on}) and not on and not self._kept.wait(wait_s):
            _stop(self.proc)   # it must not show a stop that nothing hears any more
            self._kept.wait(wait_s)

    def ask(self, text: str, closing: Optional[str] = CANCEL,
            limit_s: Optional[float] = None) -> bool:
        """Ask *text* in the window: True for Try again. Closing the window answers
        *closing* (``again``, ``cancel``, or None: the window stays and asks on). Cancel
        when the window is gone or nobody answers within *limit_s* (:data:`ASK_S`)
        seconds; both are said in the log."""
        while True:   # an answer to an earlier question that came too late
            try:
                if self._out.get_nowait() is None:
                    self._lost("closed")
            except queue.Empty:
                break
        limit_s = ASK_S if limit_s is None else limit_s
        if not self._send({"ask": worded(text), "closing": closing}):
            return False
        try:
            answer = self._out.get(timeout=limit_s)
        except queue.Empty:
            took = f"{limit_s / 60:.0f} minutes" if limit_s >= 120 else f"{limit_s:.0f} s"
            why = f"Nobody answered within {took}: Cancel."
            self._say(f"The update window asked: {text} {why}")
            self._send({"unask": why})
            return False
        if answer is None:
            self._lost("closed while it asked")
            return False
        return answer == AGAIN

    def end(self, text: str, wait_s: float = END_S + 10.0) -> None:
        """Show the outcome *text*; the window closes itself :data:`END_S` seconds later.
        Waits at most *wait_s* seconds for that."""
        self._send({"end": worded(text)})
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            self._say(f"The update window did not close within {wait_s:.0f} s; it is ended.")
            _stop(self.proc)
        self.gone = True


def _stop(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
