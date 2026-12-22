# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a thread is doing, told from the code its innermost frame stands on.

A frame is ``(file, line, function)``.
"""

from __future__ import annotations

import linecache
import re
import threading

#: (file name, function) of stdlib frames a thread sits in while it waits with
#: the GIL released.
_WAIT_SITES = frozenset({
    ("threading.py", "wait"), ("threading.py", "_wait_for_tstate_lock"),
    ("queue.py", "get"), ("selectors.py", "select"),
    ("windows_events.py", "_poll"), ("windows_events.py", "select"),
    ("thread.py", "_worker"), ("connection.py", "_exhaustive_wait"),
    ("subprocess.py", "_readerthread"),
})

#: Those of them in which an event loop waits for its next event.
_LOOP_WAIT_SITES = frozenset({
    ("selectors.py", "select"), ("windows_events.py", "_poll"),
    ("windows_events.py", "select"),
})

#: (file name, function) of localm's own frames and its window toolkits' that wait
#: for work the same way.
_LOCALM_WAIT_SITES = frozenset({
    ("config.py", "_loop_reader_main"), ("debuglog.py", "_run"),
    ("appface.py", "_run_message_loop"), ("portmux.py", "_deliver_woken_stops"),
    ("comgr_temp.py", "_watch_loop"), ("__init__.py", "mainloop"),
    ("winforms.py", "create_window"), ("winforms.py", "create"), ("gtk.py", "create_window"),
    ("qt.py", "create_window"), ("cocoa.py", "create_window"),
})

#: Source lines a thread stands on while it waits with the GIL released.
_WAIT_LINE = re.compile(
    r"\btime\.sleep\(|(?:\bq|queue)\.get\(|\.recv\(|\.accept\(|\bmainloop\(|GetMessage"
    r"|\.wait\(|\.acquire\(|\.select\(|\.poll\(|\.Run\(|\b_?app\.(?:run|exec_?)\(|\.readline\(|\bos\.read\(")

#: Source lines whose call keeps the GIL while it works or waits.
_HOLDING_LINE = re.compile(r"\bos\.utime\(|\bjson\.dumps?\(|\bPyDLL\(")


def source_line(frame, *, cached: bool = False) -> str:
    """The source line *frame* stands on, "" when the file cannot be read. With
    *cached* no file is read: "" unless ``load_lines`` or an earlier call did."""
    if cached and frame[0] not in linecache.cache:
        return ""
    return linecache.getline(frame[0], frame[1]).strip()


def load_lines(frames: list, timeout: float) -> bool:
    """Read the source files of *frames* for ``cached`` calls, waiting at most
    *timeout* seconds for the disk. True when all were read; what is still missing
    then arrives later."""
    files = {f[0] for f in frames if f[0] not in linecache.cache}
    if not files:
        return True

    def read() -> None:
        for file in files:
            linecache.getline(file, 1)

    thread = threading.Thread(target=read, name="localm-source-lines", daemon=True)
    thread.start()
    thread.join(timeout)
    return not thread.is_alive()


def waits(frame, *, cached: bool = False) -> bool:
    """Whether a thread whose innermost frame is *frame* waits with the GIL
    released, by the frame's place or by the call on its source line (*cached*: see
    ``source_line``)."""
    path, _line, func = frame
    return ((path.replace("\\", "/").rsplit("/", 1)[-1], func)
            in _WAIT_SITES | _LOCALM_WAIT_SITES
            or bool(_WAIT_LINE.search(source_line(frame, cached=cached))))


def event_loop_idles(frame) -> bool:
    """Whether an event loop thread whose innermost frame is *frame* waits for its
    next event, not in a call that blocks it."""
    path, _line, func = frame
    return (path.replace("\\", "/").rsplit("/", 1)[-1], func) in _LOOP_WAIT_SITES


def keeps_gil(frame, *, cached: bool = False) -> bool:
    """Whether *frame* stands on a call known to keep the GIL (*cached*: see
    ``source_line``)."""
    return bool(_HOLDING_LINE.search(source_line(frame, cached=cached)))
