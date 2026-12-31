# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every text of the setup window can be read to its end at each size the window can have.

The window is a real one, kept withdrawn by tests._no_window; the frame that holds all
of its pages is given each width.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests._tk_root import build_tk_root, collect_tk_garbage  # noqa: F401
from tests.test_setup_variants_parity import _gui_module

LONG = "A sentence that setup puts here later, with more words than one line of the window can hold. " * 2


@pytest.fixture()
def window(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    gui = _gui_module(tmp_path, monkeypatch)
    (tmp_path / ".venv").mkdir()
    root = build_tk_root(tk.Tk)
    root.withdraw()
    asked, geometry = [], root.geometry
    root.geometry = lambda size=None: (asked.append(size), geometry(size))[1]
    try:
        w = gui.Wizard(root, tk, ttk, filedialog)
        w.asked = asked
        w.get_uv_box.pack(padx=(gui.INDENT, 0))
        for label in (w.tooling_note, w.step_label, w.data_label):
            label.configure(text=LONG)
        yield gui, w
    finally:
        root.destroy()


def test_the_window_is_as_much_larger_as_the_text_of_the_display(tmp_path, monkeypatch):
    gui = _gui_module(tmp_path, monkeypatch)
    usual = (gui.WINDOW_SIZE, gui.SMALLEST_SIZE)
    assert gui.window_sizes(96 / 72, (1920, 1080)) == usual
    assert gui.window_sizes(1.0, (1920, 1080)) == usual
    assert gui.window_sizes(144 / 72, (2560, 1440)) == ((990, 900), (870, 780))
    assert gui.window_sizes(192 / 72, (1366, 768)) == ((1320, 668), (1160, 668))


def test_the_window_opens_with_that_size(window):
    gui, w = window
    root = w.root
    size, smallest = gui.window_sizes(float(root.tk.call("tk", "scaling")),
                                      (root.winfo_screenwidth(), root.winfo_screenheight()))
    assert root.minsize() == smallest
    assert w.asked == [f"{size[0]}x{size[1]}"]


def _resize(w, width):
    w.status.winfo_id()
    w.container.place(x=0, y=0, width=width, height=600)
    w.root.update_idletasks()
    assert w.container.winfo_width() == width


def _texts(widget, left=0):
    """(widget, pixels left of it) of every label and box below *widget*."""
    for child in widget.winfo_children():
        pad = child.pack_info().get("padx", 0) if child.winfo_manager() == "pack" else 0
        at = left + int(pad[0] if isinstance(pad, tuple) else pad)
        if child.winfo_class() in ("TLabel", "TCheckbutton", "TRadiobutton"):
            yield child, at
        yield from _texts(child, at)


@pytest.mark.parametrize("width", [660, 580, 440])
def test_no_text_is_wider_than_the_window(window, width):
    gui, w = window
    _resize(w, width)
    room = width - 2 * gui.WINDOW_PAD
    frames = [page for _, page in w.pages] + [w.choice_frame, w.uninstall_frame]
    seen = [(str(t.cget("text")), at + t.winfo_reqwidth()) for f in frames for t, at in _texts(f)]
    assert len(seen) > 40
    assert {text: needs for text, needs in seen if needs > room} == {}


def test_the_texts_widen_again_with_the_window(window):
    _gui, w = window
    _resize(w, 440)
    narrow = w.data_label.winfo_reqwidth()
    _resize(w, 900)
    assert w.data_label.winfo_reqwidth() > 1.5 * narrow


@pytest.mark.parametrize("button", ["Next", "Uninstalling..."])
def test_the_status_line_keeps_to_the_room_beside_the_buttons(window, button):
    _gui, w = window
    w.status.configure(text=LONG)
    w.action.configure(text=button)
    _resize(w, 580)
    assert 100 < w.status.winfo_reqwidth() <= w.status.winfo_width()
    assert w.action.winfo_width() >= w.action.winfo_reqwidth()


def test_a_browse_button_is_never_squeezed_by_its_path_field(window):
    _gui, w = window
    rows = [r for _, page in w.pages for r in page.winfo_children()
            if any(c.winfo_class() == "TEntry" for c in r.winfo_children())]
    assert len(rows) == 2
    for row in rows:
        placed = row.pack_slaves()
        assert [c.winfo_class() for c in placed[-2:]] == ["TButton", "TEntry"]
        assert placed[-1].pack_info()["expand"] and row.pack_info()["fill"] == "x"


def test_the_uninstall_list_and_the_install_log_wrap_like_a_terminal(window):
    _gui, w = window
    assert w.plan_text.cget("wrap") == w.log.cget("wrap") == "char"


@pytest.mark.parametrize("start", ["start_install", "start_uninstall"])
def test_the_scrollbar_of_a_log_is_never_squeezed_by_its_text(window, monkeypatch, start):
    gui, w = window
    monkeypatch.setattr(gui, "threading", SimpleNamespace(
        Thread=lambda **_: SimpleNamespace(start=lambda: None)))
    monkeypatch.setattr(gui, "ASK", None)
    monkeypatch.setattr(gui, "begin_journal", lambda *_: {})
    monkeypatch.setattr(gui, "window_steps", lambda *_: [])
    monkeypatch.setattr(gui, "take_over_bootstrap", lambda: "")
    getattr(w, start)()
    _resize(w, 580)
    assert w.log_scroll.winfo_width() == w.log_scroll.winfo_reqwidth()
    w._show_uninstall()
    w.root.update_idletasks()
    bar = next(c for c in w.uninstall_frame.winfo_children() if c.winfo_class() == "TScrollbar")
    assert bar.winfo_width() == bar.winfo_reqwidth()
