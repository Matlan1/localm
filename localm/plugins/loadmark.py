# SPDX-License-Identifier: AGPL-3.0-or-later
"""A mark on disk while a plugin loads. A mark whose process is gone names a plugin
that was loading when the process ended."""

from __future__ import annotations

import contextlib
import json
import logging
import signal
import sys
import threading
from pathlib import Path

from localm import procs, winconsole

_PREFIX = "plugin-loading-"
#: A load running this long is said on the console, and a stop from then on leaves its mark.
_SLOW_S = 60.0
_OFF = "plugins-off.json"
_log = logging.getLogger("localm.plugins")
_STOPS = tuple(s for s in (getattr(signal, name, None)
                           for name in ("SIGTERM", "SIGHUP", "SIGBREAK")) if s is not None)
#: The marks of the loads this process is in, removed when its console window closes.
_held: set = set()
_watching = False


def _folder() -> Path:
    from localm.config import home_dir
    return home_dir() / "plugin-load"


@contextlib.contextmanager
def loading(name: str):
    """Hold the mark for plugin *name* while the block runs. It is removed when the
    block ends, and when the console window closes or a stop signal that nothing else
    handles arrives. Once the block has run for _SLOW_S, the console and the log name
    the plugin, and a stop (that signal, the window, or KeyboardInterrupt) leaves the
    mark."""
    me = procs.current()
    if me is None:
        yield
        return
    path = _folder() / f"{_PREFIX}{me.pid}-{name}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": name, "pid": me.pid, "start": me.start}),
                        encoding="utf-8")
    except OSError:
        yield
        return

    global _watching
    _held.add(path)
    if not _watching:
        _watching = winconsole.unlink_on_close(_held)

    slow = threading.Event()

    def say_it_is_slow():
        slow.set()
        _held.discard(path)
        text = f"The plugin {name} has been loading for {_SLOW_S:.0f} seconds."
        _log.warning("%s", text)
        print(f"[localm] {text}", file=sys.stderr, flush=True)

    timer = threading.Timer(_SLOW_S, say_it_is_slow)
    timer.daemon = True

    def stopped(signum, _frame):
        if not slow.is_set():
            _remove(path)
        signal.signal(signum, signal.SIG_DFL)
        signal.raise_signal(signum)

    taken = []
    if threading.current_thread() is threading.main_thread():
        for signum in _STOPS:
            if signal.getsignal(signum) == signal.SIG_DFL:
                signal.signal(signum, stopped)
                taken.append(signum)
    timer.start()
    interrupted = False
    try:
        yield
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        timer.cancel()
        for signum in taken:
            signal.signal(signum, signal.SIG_DFL)
        if not (interrupted and slow.is_set()):
            _remove(path)
        _held.discard(path)


def kept_off() -> list:
    """The plugins turned off because their loading ended a start, and not turned on
    or off by anyone since."""
    try:
        value = json.loads((_folder() / _OFF).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [n for n in value if isinstance(n, str)] if isinstance(value, list) else []


def keep_off(name: str) -> None:
    """Add *name* to :func:`kept_off`."""
    _write_off({*kept_off(), name})


def forget(name: str) -> None:
    """Remove *name* from :func:`kept_off`."""
    names = kept_off()
    if name in names:
        _write_off(set(names) - {name})


def _write_off(names: set) -> None:
    try:
        _folder().mkdir(parents=True, exist_ok=True)
        (_folder() / _OFF).write_text(json.dumps(sorted(names)), encoding="utf-8")
    except OSError as e:
        _log.warning("the list of plugins left off could not be saved: %s", e)


def take_blamed() -> list:
    """The names of plugins whose loading process is gone, removing their marks. A mark
    that cannot be read is removed and names nothing."""
    names = []
    for path in _folder().glob(f"{_PREFIX}*.json"):
        try:
            mark = json.loads(path.read_text(encoding="utf-8"))
            entry = procs.Entry(int(mark["pid"]), mark["start"], "plugin load")
            if procs.alive(entry):
                continue
            names.append(str(mark["name"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        _remove(path)
    return names


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        _log.warning("the plugin load mark %s could not be removed: %s", path, e)
