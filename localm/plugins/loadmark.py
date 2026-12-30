# SPDX-License-Identifier: AGPL-3.0-or-later
"""A mark on disk while a plugin loads. A mark whose process is gone names a plugin
that was loading when the process ended."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import signal
import sys
import threading
from pathlib import Path

from localm import winconsole

#: A load running this long is said on the console, and a stop from then on leaves its mark.
_SLOW_S = 60.0
_OFF = "plugins-off.json"
#: The folder under the data folder and the file-name start of the marks; procs names the
#: same two for the marks it removes.
_DIR = "plugin-load"
_PREFIX = "plugin-loading-"
_log = logging.getLogger("localm.plugins")
_STOPS = tuple(s for s in (getattr(signal, name, None)
                           for name in ("SIGTERM", "SIGHUP", "SIGBREAK")) if s is not None)
#: The marks of the loads this process is in, removed when its console window closes.
_held: set = set()
#: The marks of the loads in progress in this process.
_running: set = set()
_watching = False


def _host() -> str:
    """The machine or container this process runs on, the same after it restarts."""
    from localm import procid
    return "|".join((sys.platform, procid.machine_guid(), procid.linux_machine_id(), platform.node()))


def _folder() -> Path:
    from localm.config import home_dir
    return home_dir() / _DIR


@contextlib.contextmanager
def loading(name: str):
    """Hold the mark for plugin *name* while the block runs. It is removed when the
    block ends, when the console window closes or a stop signal that nothing else
    handles arrives, and when LocaLM ends the process itself (procs.ended). Once the
    block has run for _SLOW_S, the console and the log name the plugin, the mark says
    so, and a stop of any of these kinds leaves it."""
    procs = sys.modules.get("localm.procs")
    me = None if procs is None else procs.current()
    if me is None:
        yield
        return
    path = _folder() / f"{_PREFIX}{me.pid}-{name}.json"
    mark = {"name": name, "pid": me.pid, "start": me.start, "host": _host()}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(mark), encoding="utf-8")
    except OSError:
        yield
        return

    global _watching
    _running.add(path)
    _held.add(path)
    if not _watching:
        _watching = winconsole.unlink_on_close(_held)

    slow = threading.Event()
    # Held while the mark is rewritten or removed at the end of the block.
    over = threading.Lock()
    ended = threading.Event()

    def say_it_is_slow():
        with over:
            if ended.is_set():
                return
            slow.set()
            _held.discard(path)
            try:
                from localm.storekit import replace_file
                replace_file(path, json.dumps({**mark, "slow": True}).encode("utf-8"))
            except OSError as e:
                _log.debug("the load mark of %s could not be rewritten: %s", name, e)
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
        with over:
            ended.set()
            if not (interrupted and slow.is_set()):
                _remove(path)
        _held.discard(path)
        _running.discard(path)


def kept_off() -> list:
    """The plugins turned off because their loading ended a start, and not turned on
    or off by anyone since."""
    try:
        value = json.loads((_folder() / _OFF).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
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
        from localm.storekit import replace_file
        replace_file(_folder() / _OFF, json.dumps(sorted(names)).encode("utf-8"))
    except OSError as e:
        _log.warning("the list of plugins left off could not be saved: %s", e)


def take_blamed() -> list:
    """The names of plugins whose loading process is gone, removing their marks. A mark
    with this process's pid and no load in progress here is from before the process
    replaced its program, and counts as gone. A mark of another machine or container is
    left alone. A mark that cannot be read is removed and names nothing. Where the
    process record did not load, nothing is named and every mark stays."""
    procs = sys.modules.get("localm.procs")
    names = []
    if procs is None:
        return names
    for path in _folder().glob(f"{_PREFIX}*.json"):
        try:
            mark = json.loads(path.read_text(encoding="utf-8"))
            entry = procs.Entry(int(mark["pid"]), mark["start"], "plugin load")
            if mark.get("host", _host()) != _host():
                continue
            if procs.alive(entry) and (entry.pid != os.getpid() or path in _running):
                continue
            names.append(str(mark["name"]))
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            pass
        _remove(path)
    return names


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        _log.warning("the plugin load mark %s could not be removed: %s", path, e)
