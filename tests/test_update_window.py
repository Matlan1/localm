# SPDX-License-Identifier: AGPL-3.0-or-later
"""The small update window (``localm.update_mechanism.window`` and ``window_tk``): it
shows the progress of an update a server hands over, asks "Try again" or "Cancel" about
what is in the way, closes itself at the end, and where no window can be shown the
update goes on without it and says so."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from localm.update_mechanism import applier, window, window_tk
from tests import _update_mechanism as um
from tests._no_window import allow_window
from tests._tk_root import build_tk_root, collect_tk_garbage  # noqa: F401
from tests.test_update_applier import Update, _end, _free_port
from tests.test_update_gate import HIDDEN, ID, REPO


@pytest.fixture
def update(tmp_path):
    return Update(tmp_path / "inst")


def _tk_root():
    import tkinter as tk
    root = build_tk_root(tk.Tk)
    root.withdraw()
    return root


def _pump(root, until, limit_s: float = 10.0) -> None:
    deadline = time.monotonic() + limit_s
    while not until() and time.monotonic() < deadline:
        try:
            root.update()
        except Exception:   # noqa: BLE001  (TclError once the window closed itself)
            return
        time.sleep(0.02)


def test_the_window_shows_the_progress_asks_and_closes_itself():
    """The widgets for real: lines of progress, a question whose buttons answer Try
    again and Cancel, closing the window while it asks is Cancel and is refused while the
    update runs, and the outcome closes the window by itself."""
    with allow_window():
        root = _tk_root()
        answers: list = []
        closed: list = []
        shown = window_tk.UpdateWindow(root, answers.append, lambda: closed.append(True))
        shown.say("Replacing the files of localm 1 by those of 2...")
        shown.say("Ending chat (pid 7)...")
        assert shown.lines() == ["Replacing the files of localm 1 by those of 2...",
                                 "Ending chat (pid 7)..."]
        shown._close_pressed()
        assert not closed, "the window closed while the update ran"
        shown.ask("x.dll is held by editor (pid 9). Close that program, then try again.")
        root.update()
        assert shown.buttons.winfo_manager() == "pack"
        assert "editor (pid 9)" in shown.question.cget("text")
        shown.again.invoke()
        assert answers == [window_tk.AGAIN]
        assert shown.buttons.winfo_manager() == ""
        shown.ask("Still held.")
        shown.cancel.invoke()
        shown.ask("Still held.")
        shown._close_pressed()
        assert answers == [window_tk.AGAIN, window_tk.CANCEL, window_tk.CANCEL]
        assert not closed
        shown.say("Starting localm 2...")
        before = shown.lines()
        shown.end("Updated to localm 2.", close_after_s=0.2)
        assert shown.heading.cget("text") == "Updated to localm 2."
        assert shown.lines() == before, "the outcome is the heading, not another line"
        _pump(root, lambda: bool(closed))
        assert closed == [True]


def test_the_window_keeps_only_its_last_lines():
    with allow_window():
        root = _tk_root()
        shown = window_tk.UpdateWindow(root, lambda _a: None)
        for i in range(window_tk.LINES + 30):
            shown.say(f"line {i}")
        assert shown.lines()[0] == "line 30" and len(shown.lines()) == window_tk.LINES
        shown.close()


#: The real window program, run as the applier runs it, with every window it makes
#: withdrawn, so that nothing shows on the desktop.
_WITHDRAWN = """\
import importlib.util, sys, tkinter
_Tk = tkinter.Tk


class Withdrawn(_Tk):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.withdraw()
        self.deiconify = lambda: None


tkinter.Tk = Withdrawn
spec = importlib.util.spec_from_file_location("window_tk", PROGRAM)
program = importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)
sys.exit(program.main())
"""


def test_the_window_program_opens_and_closes_itself_after_the_outcome(tmp_path):
    """The real program in its own process, as the applier starts it (withdrawn): it
    says it is shown, takes lines, and ends by itself once it showed the outcome."""
    stand_in = tmp_path / "withdrawn.py"
    stand_in.write_text(_WITHDRAWN.replace("PROGRAM", repr(str(window.PROGRAM))),
                        encoding="utf-8")
    said: list = []
    shown = window.Window.start(said.append, stand_in)
    if shown is None:
        pytest.skip(f"no window can be made here: {said}")
    shown.say("Starting localm 2...")
    begun = time.monotonic()
    shown.end("Updated to localm 2.")
    took = time.monotonic() - begun
    assert shown.proc.returncode == 0 and said == []
    assert window_tk.END_S - 1 <= took < window_tk.END_S + 10


def test_the_icon_of_the_gui_is_found_above_the_program_wherever_it_runs(tmp_path):
    """The icon is the GUI's, found in the nearest folder above the program that has it:
    the source tree, or the install whose update copy runs it."""
    icon = REPO / "localm" / "plugins" / "gui" / "static" / "icon-192.png"
    assert window_tk.icon_file(window.PROGRAM) == icon
    install = tmp_path / "inst"
    um.write(install, {"localm/plugins/gui/static/icon-192.png": ""})
    run = install / ".localm-update" / ID / "applier" / "update_mechanism" / "window_tk.py"
    assert window_tk.icon_file(run) == install / "localm/plugins/gui/static/icon-192.png"
    assert window_tk.icon_file(tmp_path / "elsewhere" / "window_tk.py") is None


def test_a_window_without_the_icon_says_so_in_the_log(tmp_path):
    """The real program, copied where no icon is above it: it shows Tk's icon and the
    update's log says why."""
    for name in ("window.py", "window_tk.py"):
        (tmp_path / name).write_bytes((window.PROGRAM.parent / name).read_bytes())
    stand_in = tmp_path / "withdrawn.py"
    stand_in.write_text(_WITHDRAWN.replace("PROGRAM", repr(str(tmp_path / "window_tk.py"))),
                        encoding="utf-8")
    said: list = []
    shown = window.Window.start(said.append, stand_in)
    if shown is None:
        pytest.skip(f"no window can be made here: {said}")
    shown.end("Done.", wait_s=window.END_S + 20)
    assert len(said) == 1 and said[0].startswith("The update window shows Tk's icon: no "
                                                 "localm/plugins/gui/static/icon-192.png "
                                                 "above "), said


@pytest.mark.parametrize("light, want", [(1, "light"), (0, "dark")])
def test_the_window_follows_the_theme_windows_gives_apps(light, want):
    """``AppsUseLightTheme`` 1 is light and 0 dark; a setting that cannot be read is
    light. The colours are the GUI's of that theme."""
    assert window_tk.theme("win32", windows_light=lambda: light) == want

    def unreadable() -> int:
        raise FileNotFoundError("no such value")
    assert window_tk.theme("win32", windows_light=unreadable) == "light"
    with allow_window():
        root = _tk_root()
        shown = window_tk.UpdateWindow(root, lambda _a: None, which=want)
        c = window_tk.THEMES[want]
        assert root.cget("bg") == c["bg"] and shown.text.cget("fg") == c["text-dim"]
        assert shown.heading.cget("fg") == c["text"]
        assert shown.again.cget("bg") == c["bg"] and shown.cancel.cget("fg") == c["text-dim"]
        shown.close()


def test_the_buttons_are_rounded_alike_change_under_the_mouse_and_take_the_keyboard():
    with allow_window():
        root = _tk_root()
        root.geometry("+-4000+-4000")
        root.deiconify()
        answers: list = []
        shown = window_tk.UpdateWindow(root, answers.append, which="light")
        shown.ask("Still held.")
        root.update()
        c, buttons = window_tk.THEMES["light"], (shown.again, shown.cancel)

        def height(b) -> int:
            return int(root.tk.call("image", "height", root.tk.splitlist(b.cget("image"))[0]))

        def pixel(b, x: int, y: int) -> tuple:
            return tuple(root.tk.call(root.tk.splitlist(b.cget("image"))[0], "get", x, y))

        def rgb(colour: str) -> tuple:
            return tuple(bytes.fromhex(colour[1:]))
        assert shown.question.cget("fg") == c["text"]
        assert height(shown.again) == height(shown.cancel) > 30
        assert shown.again.cget("font") == shown.cancel.cget("font")
        for button in buttons:
            assert pixel(button, 0, 0) == rgb(c["bg"]), "the corner is not rounded away"
        assert pixel(shown.again, 2, height(shown.again) // 2) == rgb(c["accent"])
        assert pixel(shown.cancel, 0, height(shown.cancel) // 2) == rgb(c["border"])
        for button in buttons:
            rest = button.cget("image")
            button.event_generate("<Enter>")
            assert button.cget("image") != rest
            button.event_generate("<Leave>")
            assert button.cget("image") == rest
        for button, key in ((shown.again, "<Return>"), (shown.cancel, "<space>")):
            shown.ask("Still held.")
            button.focus_force()
            root.update()
            before = len(answers)
            button.event_generate(key)
            _pump(root, lambda n=before: len(answers) > n)   # Tk presses 100 ms after Space
        assert answers == [window_tk.AGAIN, window_tk.CANCEL]
        shown.close()


@pytest.mark.parametrize("said, want", [
    ("Dark", "dark"), ("", "light"), ("'prefer-dark'", "dark"), ("'default'", "light"),
    ("Adwaita:dark", "dark")])
def test_the_window_follows_the_dark_preference_of_the_desktop(said, want):
    assert window_tk.theme("darwin", desktop=lambda: said) == want
    assert window_tk.theme("linux", desktop=lambda: said) == want

    def missing() -> str:
        raise FileNotFoundError("gsettings")
    assert window_tk.theme("linux", desktop=missing) == "light"


def _css_blocks() -> dict:
    """The CSS variables of the GUI's dark (``:root``) and light theme, and the rules
    the window takes its sizes from."""
    import re
    css = (REPO / "localm" / "plugins" / "gui" / "static" / "style.css").read_text(
        encoding="utf-8")

    def block(selector: str) -> str:
        found = re.search(r"(?m)^" + re.escape(selector) + r"\s*\{([^}]*)\}", css)
        assert found, selector
        return found.group(1)

    def props(text: str) -> dict:
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        return {k.strip(): v.strip() for k, v in re.findall(r"([-\w]+)\s*:\s*([^;]+);", text)}
    return {name: props(block(sel)) for name, sel in (
        ("dark", ":root"), ("light", '[data-theme="light"]'), ("logo", "#logo"),
        ("body", "html, body"), ("primary", ".btn-primary"), ("secondary", ".btn-secondary"))}


def test_the_window_uses_the_design_of_the_gui():
    """The colours, the type family, the sizes and the button padding of the window are
    the GUI's own (``style.css``), for both themes."""
    css = _css_blocks()
    for which in ("dark", "light"):
        for name, value in window_tk.THEMES[which].items():
            assert css[which][f"--{name}"].lower() == value, (which, name)
    families = [f.strip().strip('"') for f in css["dark"]["--sans"].split(",")]
    assert list(window_tk.SANS) == families[:len(window_tk.SANS)]
    assert css["logo"]["font-size"] == f"{window_tk.SIZES['logo']}px"
    assert css["logo"]["font-weight"] == "600"
    for name in ("body", "primary", "secondary"):
        assert float(css[name]["font-size"].removesuffix("px")) == window_tk.SIZES[name]
    for name in ("primary", "secondary"):
        assert css[name]["padding"] == "{}px {}px".format(*window_tk.PADDING[name])
        assert css[name]["border-radius"] == f"{window_tk.RADIUS}px"
    assert css["primary"]["color"] == window_tk.ON_ACCENT
    assert css["primary"]["background"] == "var(--accent)"


def test_without_a_window_the_update_is_told_why_and_goes_on(monkeypatch, tmp_path):
    """Tk that cannot start (here a Tcl library that is not there, as on a desktop
    without Tk) is said with its reason, and nothing waits for the window."""
    monkeypatch.setenv("TCL_LIBRARY", str(tmp_path / "no-tcl"))
    said: list = []
    begun = time.monotonic()
    assert window.Window.start(said.append) is None
    assert time.monotonic() - begun < window.SHOW_S
    assert len(said) == 1 and said[0].startswith("The update window cannot be shown (")
    assert said[0].endswith("; the update goes on without it.")
    assert "TclError" in said[0]


#: A window program that shows nothing: it writes what it was sent to the file ``LOG``
#: (outside the update's folder, which the update deletes) and answers the questions
#: with ``ANSWERS`` in order: ``hang`` answers nothing, ``exit`` ends the program.
_FAKE = """\
import json, sys
log = open(LOG, 'a', encoding='utf-8')
answers = iter(ANSWERS)
print('shown', flush=True)
for line in sys.stdin:
    log.write(line)
    log.flush()
    if 'ask' in json.loads(line):
        answer = next(answers, 'cancel')
        if answer == 'exit':
            sys.exit(4)
        if answer != 'hang':
            print(answer, flush=True)
"""


def _fake(path, log, answers) -> Path:
    """The program :data:`_FAKE` at *path*, logging to *log*, answering *answers*."""
    path.write_text(_FAKE.replace("LOG", repr(str(log))).replace("ANSWERS", repr(answers)),
                    encoding="utf-8")
    return path


def _sent(log) -> list:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_a_question_nobody_answers_is_cancelled_at_its_deadline(tmp_path):
    """A window that never answers (nobody at the desktop, a stalled window): the
    question is answered Cancel once its time is up, taken back in the window, and the
    log says so; the window still gets the outcome."""
    log = tmp_path / "window.log"
    said: list = []
    shown = window.Window.start(said.append, _fake(tmp_path / "w.py", log, ["hang"]))
    assert shown is not None, said
    begun = time.monotonic()
    assert shown.ask("x.dll is held by editor (pid 9).", limit_s=1.0) is False
    assert 1.0 <= time.monotonic() - begun < 10
    assert said == ["The update window asked: x.dll is held by editor (pid 9). "
                    "Nobody answered within 1 s: Cancel."]
    shown.end("The update to 2 was not started.")
    sent = _sent(log)
    assert sent[0] == {"ask": "x.dll is held by editor.", "closing": "cancel"}
    assert sent[1] == {"unask": "Nobody answered within 1 s: Cancel."}
    assert sent[-1] == {"end": "The update to 2 was not started."}


def test_a_window_that_ends_while_it_asks_is_cancel_and_is_said(tmp_path):
    """The window program ends while it asks: Cancel at once, and the log says that the
    window is gone; later lines and questions go nowhere and wait for nothing."""
    log = tmp_path / "window.log"
    said: list = []
    shown = window.Window.start(said.append, _fake(tmp_path / "w.py", log, ["exit"]))
    assert shown is not None, said
    begun = time.monotonic()
    assert shown.ask("Still held.") is False
    assert time.monotonic() - begun < 10
    assert said == ["The update window closed while it asked (exit status 4); the update "
                    "goes on without it."]
    shown.say("Putting localm 1 back...")
    assert shown.ask("Again?") is False and shown.gone
    shown.end("Done.")
    assert len(said) == 1


def test_a_late_answer_does_not_answer_the_next_question(tmp_path):
    """An answer that comes after its question was taken back is not taken for the
    answer to the next one."""
    log = tmp_path / "window.log"
    shown = window.Window.start(lambda _t: None,
                                _fake(tmp_path / "w.py", log, ["again", "hang"]))
    assert shown is not None
    shown._out.put(window.AGAIN)   # as if it came in after its question timed out
    assert shown.ask("Held.", limit_s=1.0) is True
    shown._out.put(window.AGAIN)
    assert shown.ask("Held again.", limit_s=1.0) is False
    shown.end("Done.")


def test_the_put_back_question_cannot_be_answered_by_closing_the_window(tmp_path):
    """While the old version is put back, Cancel leaves a mix: closing the window is no
    answer then (``closing`` null), the window stays and asks on; any other question is
    answered Cancel by closing it."""
    log = tmp_path / "window.log"
    update = applier.Applier.__new__(applier.Applier)
    update.lines, update.window, update.ask_back = ["Replacing..."], None, None
    update.root, update.id, update.h = tmp_path, ID, {"old": "1"}
    update.show_window(_fake(tmp_path / "w.py", log, ["cancel", "again"]))
    assert update.window is not None
    assert update._held("x.dll is held") is False
    assert update._held_back("x.dll is held") is True
    update.close_window("Done.")
    asks = [m for m in _sent(log) if "ask" in m]
    assert [m["closing"] for m in asks] == ["cancel", None], asks
    assert "Cancel leaves LocaLM 1 not put back completely" in asks[1]["ask"]
    with allow_window():
        root = _tk_root()
        answers: list = []
        closed: list = []
        real = window_tk.UpdateWindow(root, answers.append, lambda: closed.append(True))
        real.ask("Held while putting back.", closing=None)
        real._close_pressed()
        assert answers == [] and real.asking and not closed
        real.cancel.invoke()
        assert answers == [window_tk.CANCEL]
        real.close()


def test_a_server_update_asks_in_its_window_about_a_process_in_the_way(update, tmp_path):
    """Server mode, whose console nobody sees: a process nobody agreed to end is named in
    the window with Try again and Cancel; Try again looks again, Cancel leaves the old
    version, and the window gets every line and the outcome."""
    run = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    log = tmp_path / "window.log"
    _fake(run / "window_tk.py", log, ["again", "cancel"])
    other = subprocess.Popen([sys.executable, "-m", "localm", "stay"], cwd=str(update.root),
                             env=update.env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, **HIDDEN)
    assert other.stdout is not None and other.stdin is not None
    assert other.stdout.readline().startswith("STARTED ")
    try:
        proc = update.apply(mode=applier.SERVER,
                            watch={"host": "127.0.0.1", "port": _free_port(), "scheme": "http"})
        waiting = update.waiter()
        (_, err), _ = _end(proc, waiting)
        assert proc.returncode == 1, err
        assert update.is_old()
        assert log.is_file(), err
        sent = _sent(log)
        asks = [m["ask"] for m in sent if "ask" in m]
        assert len(asks) == 2 and all(a.startswith("LocaLM is still open: ") for a in asks), sent
        # The outcome once, as the window's heading; the lines say what led to it.
        note = window.worded(update.result()["note"])
        assert sent[-1] == {"end": note} and "was not started" in note
        assert note not in [m.get("say") for m in sent], sent
    finally:
        other.stdin.close()
        _end(other)


def test_the_tests_run_the_applier_without_a_window():
    """The applier copies of the tests carry the window program that shows nothing."""
    out = subprocess.run([sys.executable, "-I", "-S", "-c", um.WINDOWLESS],
                         capture_output=True, text=True, **HIDDEN)
    assert json.loads(out.stdout)["error"] and os.path.basename(window.PROGRAM) == "window_tk.py"


#: The real window program, withdrawn, that writes the heading it shows to OUT.
_HEADING = _WITHDRAWN.replace("sys.exit(program.main())\n", """\
_shown = program.UpdateWindow


class Recorded(_shown):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        with open(OUT, "w", encoding="utf-8") as f:
            f.write(self.heading.cget("text"))


program.UpdateWindow = Recorded
sys.exit(program.main())
""")


@pytest.mark.parametrize("back, heading", [(False, window.UPDATING), (True, window.GOING_BACK)])
def test_the_window_says_whether_localm_is_updated_or_goes_back(tmp_path, back, heading):
    """The real program, started as the applier starts it: a downgrade is headed as going
    back to an earlier version, an update as being updated."""
    out = tmp_path / "heading.txt"
    stand_in = tmp_path / "withdrawn.py"
    stand_in.write_text(_HEADING.replace("PROGRAM", repr(str(window.PROGRAM)))
                        .replace("OUT", repr(str(out))), encoding="utf-8")
    said: list = []
    shown = window.Window.start(said.append, stand_in, back=back)
    if shown is None:
        pytest.skip(f"no window can be made here: {said}")
    shown.end("Went back to localm 1." if back else "Updated to localm 2.")
    assert out.read_text(encoding="utf-8") == heading


@pytest.mark.parametrize("downgrade", [False, True])
def test_the_applier_asks_for_the_going_back_window_only_for_a_downgrade(monkeypatch,
                                                                       downgrade):
    import types
    asked: list = []
    monkeypatch.setattr(window.Window, "start",
                        classmethod(lambda cls, say, program=None, show_s=0, back=False, preparing=False:
                                    asked.append(back)))
    handoff = {"downgrade": True} if downgrade else {}
    from typing import cast
    stand_in = cast(applier.Applier, types.SimpleNamespace(h=handoff, lines=[], window=None,
                                                          _prepared=lambda: True))
    applier.Applier.show_window(stand_in)
    assert asked == [downgrade]


@pytest.mark.parametrize("downgrade, ended", [(False, window.UPDATE_ENDED),
                                              (True, window.GOING_BACK_ENDED)])
def test_a_window_left_open_says_which_way_the_update_went(downgrade, ended):
    """A window still open after the update stopped closes with the outcome of its
    direction: going back for a downgrade, the update otherwise."""
    import types
    from typing import cast
    closed: list = []
    handoff = {"downgrade": True} if downgrade else {}
    stand_in = cast(applier.Applier, types.SimpleNamespace(h=handoff,
                                                           close_window=closed.append))
    applier.Applier.end_window(stand_in)
    assert closed == [ended]


def test_the_window_can_be_closed_only_while_the_update_is_prepared():
    """While preparing the window heads so, says it can be closed and closing it asks to
    stop; afterwards it is headed as the update again and closing does nothing."""
    with allow_window():
        root = _tk_root()
        answers: list = []
        shown = window_tk.UpdateWindow(root, answers.append, heading=window.GOING_BACK)
        shown.stop_allowed(True)
        assert shown.heading.cget("text") == window.PREPARING_BACK
        assert shown.hint.winfo_manager() == "pack" and shown.hint.cget("text") == window.STOP_HINT
        shown.stop_allowed(False)
        assert answers == [window.KEPT] and shown.heading.cget("text") == window.GOING_BACK
        assert shown.hint.winfo_manager() == ""
        shown._close_pressed()
        assert answers == [window.KEPT]
        shown.stop_allowed(True)
        shown._close_pressed()
        shown._close_pressed()
        assert answers == [window.KEPT, window.STOP]
        assert shown.heading.cget("text") == window.STOPPING
        shown.stop_allowed(False)
        assert answers == [window.KEPT, window.STOP, window.KEPT]
        assert shown.heading.cget("text") == window.STOPPING
        shown.close()


def test_the_window_program_says_it_will_stop_no_more(tmp_path):
    """The real program over its pipes: ending the stoppable time is answered at once."""
    stand_in = tmp_path / "withdrawn.py"
    stand_in.write_text(_WITHDRAWN.replace("PROGRAM", repr(str(window.PROGRAM))),
                        encoding="utf-8")
    said: list = []
    shown = window.Window.start(said.append, stand_in)
    if shown is None:
        pytest.skip(f"no window can be made here: {said}")
    shown.stoppable(True)
    begun = time.monotonic()
    shown.stoppable(False, wait_s=20.0)
    assert time.monotonic() - begun < 10
    assert not shown.stopped.is_set()
    shown.end("Done.")


def test_a_window_that_does_not_say_it_will_stop_no_more_is_ended(tmp_path):
    """A window that stays silent could still show a stop the update no longer hears."""
    said: list = []
    shown = window.Window.start(said.append, _fake(tmp_path / "w.py", tmp_path / "w.log", []))
    assert shown is not None, said
    shown.stoppable(False, wait_s=1.0)
    assert shown.proc.wait(timeout=10) is not None
    shown.end("Done.")


#: Lines of real updates and what the window says for them; None: nothing.
_LINES = [
    ("Ending what localm 0.3.6 left running (pid 8320, 10228)...", "Closing LocaLM 0.3.6..."),
    ("Waiting until localm 0.3.6 has stopped...", "Closing LocaLM 0.3.6..."),
    ("Ending chat (pid 7), coder (pid 9)...", "Closing chat, coder..."),
    ("Fetching Python packages: anyio 4.16.0, av 19.1.0 and 30 more ...", "Fetching 32 Python packages..."),
    ("INFO    localm: localm: memory priority very low (read back 1)", None),
    ("WARNING localm.browser.provision: playwright install --dry-run exited with 1:", None),
    ("it is read as is and not rewritten.", None),
    ("Downloading the uv 0.13.17 installer ...", None),
    ("everything's installed!", None),
    (r"D:\a\trial\LocaLM\.localm-update\ca722789f9be\uv\new ...", None),
    ("Downloading https://github.com/ggml-org/llama.cpp/releases/download/b1/x.zip", None),
    ("OK - cpu runtime loads on this machine.", None),
    ("Replacing the uv inside localm by uv 0.13.17...", None),
    ("Replacing the files of localm 0.3.6 by those of 0.3.8...",
     "Replacing the files of LocaLM 0.3.6 by those of 0.3.8..."),
    ("Replacing the cpu runtime...", "Replacing the cpu runtime..."),
    ("Checking that localm 0.3.8 starts...", "Checking that LocaLM 0.3.8 starts..."),
    ("Waiting until localm 0.3.8 answers...", "Waiting until LocaLM 0.3.8 answers..."),
    ("Fetching ComfyUI 0123456789ab (from ba9876543210) from a/b ...", "Fetching ComfyUI..."),
]


def _shown_by(log, *lines) -> list:
    shown = window.Window.start(lambda _t: None, _fake(log.with_suffix(".py"), log, []))
    assert shown is not None
    for line in lines:
        shown.say(line)
    shown.end("Done.")
    return _sent(log)[:-1]


def test_the_window_says_only_what_a_person_needs(tmp_path):
    for n, (line, said) in enumerate(_LINES):
        got = _shown_by(tmp_path / f"{n}.log", line)
        assert [m.get("say") or m.get("count") for m in got] == ([said] if said else []), line


def test_a_download_is_one_line_that_counts_up(tmp_path):
    got = _shown_by(tmp_path / "w.log", "Fetching the cpu runtime b13683...", "    0%  (26 MB)",
                    "   45%  (26 MB)", "  100%  (26 MB)", "Downloading sd.cpp: 10% of 40 MB")
    assert got == [{"count": "Downloading the cpu runtime..."},
                   {"count": "Downloading the cpu runtime: 0% of 26 MB"},
                   {"count": "Downloading the cpu runtime: 45% of 26 MB"},
                   {"count": "Downloading the cpu runtime: 100% of 26 MB"},
                   {"count": "Downloading sd.cpp: 10% of 40 MB"}]
    with allow_window():
        root = _tk_root()
        real = window_tk.UpdateWindow(root, lambda _a: None)
        real.say("Closing LocaLM 0.3.6...")
        real.count("Downloading: 0%")
        real.count("Downloading: 45%")
        real.say("Replacing the cpu runtime...")
        real.count("Downloading: 1%")
        assert real.lines() == ["Closing LocaLM 0.3.6...", "Downloading: 45%",
                                "Replacing the cpu runtime...", "Downloading: 1%"]
        real.close()


def test_the_window_words_questions_and_outcomes_for_a_person():
    question = ("these processes of localm run and nobody agreed to end them: chat (pid 4312). "
                "Close them, then try again; cancel leaves localm 0.3.7b3 as it is.")
    assert window.worded(question) == (
        "LocaLM is still open: chat. Close it, then press Try again. Cancel leaves LocaLM "
        "0.3.7b3 as it is.")
    assert window.worded("The update to 0.3.8 was not started: these processes of localm run and "
                         "nobody agreed to end them: chat (pid 4312)") == (
        "The update to 0.3.8 was not started: LocaLM is still open: chat")
    note = r"1 file(s) that were your own (localm/updater.py) are in \\?\D:\x\.localm-update\kept."
    assert window.worded(note) == (
        r"1 file(s) that were your own (localm/updater.py) are in D:\x\.localm-update\kept.")
    assert window.worded("Updated to localm 0.3.8.") == "Updated to LocaLM 0.3.8."


def test_the_window_opens_headed_as_preparing(tmp_path):
    out = tmp_path / "heading.txt"
    stand_in = tmp_path / "withdrawn.py"
    stand_in.write_text(_HEADING.replace("PROGRAM", repr(str(window.PROGRAM))).replace("OUT", repr(str(out)))
                        .replace("        with open(", "        self.root.after(500, lambda: open(")
                        .replace(', "w", encoding="utf-8") as f:\n            f.write(self.heading.cget("text"))',
                                 ', "w", encoding="utf-8").write(self.heading.cget("text")))'), encoding="utf-8")
    said: list = []
    shown = window.Window.start(said.append, stand_in, preparing=True)
    if shown is None:
        pytest.skip(f"no window can be made here: {said}")
    time.sleep(2)
    shown.end("Done.")
    assert out.read_text(encoding="utf-8") == window.PREPARING


#: The files whose sentences an update says, and the calls that say them.
_SOURCES = ("update_mechanism/applier.py", "update_mechanism/steps_update.py",
            "update_mechanism/steps_packages.py", "cli/update_prepare.py", "updater_components.py",
            "media/managed_comfy_update.py", "browser/provision.py", "media/sdcpp/runtime.py",
            "media/koboldcpp/runtime.py")
#: The sentences the window leaves to the log, each value written as 7.
_LOG_ONLY = {
    "The update cannot be made: 7",
    "Press Ctrl+C to stop the update; nothing has been changed yet.",
    "What the server of localm 7 restarted into could not be ended: 7",
    "Replacing the uv inside localm by uv 7...",
    "Stopping the managed ComfyUI (pid 7)...",
    "Moving custom node 7 to 7 (from 7) ...",
    "Already at the pinned ComfyUI (7); re-verifying patches ...",
    "patch 7: 7 (7)",
    "Reinstalling ComfyUI requirements into the managed venv ...",
    "The 7 is ready (7): 7",
    "The 7 runtime did not work here (7); 7.",
    "7. Until then localm uses the installed 7 runtime.",
    "Testing the 7 (7)...",
    "The native image and video runtime is damaged (missing or incomplete: 7); localm downloads it again.",
    "Installing the 7 (stable-diffusion.cpp 7, 7): 7",
    "The 7 runtime could not be downloaded (7); using the installed 7 runtime.",
    "Native music runtime ready (KoboldCpp 7, 7 build)",
    "Installing the native music runtime (KoboldCpp 7, 7 build, 7 MB)",
    "Unpacking the native music runtime...",
}


def _written(node) -> str:
    """The sentence of the source *node*, each value as 7; "" when it is not written there."""
    import ast
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_written(part) if isinstance(part, ast.Constant) else "7" for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return (_written(node.left) or "7") + (_written(node.right) or "7")
    return ""


def _sentences() -> set:
    import ast
    found = set()
    for name in _SOURCES:
        for node in ast.walk(ast.parse((REPO / "localm" / name).read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and node.args):
                continue
            call = node.func
            said = call.id if isinstance(call, ast.Name) else (
                call.attr if isinstance(call, ast.Attribute) and isinstance(call.value, ast.Name)
                and call.value.id == "self" else "")
            if said in ("say", "_say", "on_progress") and _written(node.args[0]):
                found.add(_written(node.args[0]))
    return found


def test_every_sentence_of_an_update_is_shown_or_known_to_stay_in_the_log():
    """A reworded or new sentence fails here until the window shows it or it is listed."""
    sentences = _sentences()
    assert len(sentences) > 40
    hidden = set()
    for sentence in sentences:
        sent: list = []
        shown = window.Window.__new__(window.Window)
        shown._loading, shown._last, shown._send = "the x", "", sent.append
        shown.say(sentence)
        if not sent:
            hidden.add(sentence)
    assert hidden == _LOG_ONLY
