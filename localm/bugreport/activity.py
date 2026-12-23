# SPDX-License-Identifier: AGPL-3.0-or-later
"""The last activity of a running server, kept in a file beside its crash marker so that
a crash report can show it."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Optional

import localm.bugreport as _br
from localm.bugreport.crash_guard import _audit
from localm.debuglog import _OffThreadFileHandler, logger, set_activity_sink

# Most bytes of the file. A line that would pass it first drops the older half.
_MAX_BYTES = 128 * 1024


def _append_bounded(fh, data: bytes) -> None:
    """Write *data* at the end of *fh*, dropping its older half first when it would
    pass ``_MAX_BYTES``."""
    size = fh.seek(0, os.SEEK_END)
    if size + len(data) > _MAX_BYTES:
        fh.seek(max(0, size - _MAX_BYTES // 2))
        newer = fh.read().partition(b"\n")[2]
        fh.seek(0)
        fh.write(newer)
        fh.truncate()
    fh.write(data[-_MAX_BYTES // 2:])


class _ActivityFile(_OffThreadFileHandler):
    """The recent-activity entries of this run in the file *path*, without chat
    content, written on this handler's own writer thread. It asks
    ``audit.diagnostics_allowed`` for an empty entry and at most once a second for the
    others: once that is False the file is deleted and nothing is written any more. An
    entry logged for a private request is written only when diagnostics are kept in
    privacy mode too. Raises OSError when *path* cannot be created."""

    def __init__(self, path) -> None:
        super().__init__(path, mode="w", encoding="utf-8", delay=True)
        self._io_lock = threading.Lock()
        self._asked = 0.0
        self._fh = open(path, "w+b", buffering=0)

    def keep(self, entry: str) -> None:
        """Queue *entry* (one or more lines). Never waits for the disk or for
        ``_io_lock``, also when a write of this file logged it."""
        self.writer().queue(entry, _audit().request_is_privacy())

    def _write(self, text: str, record) -> None:
        """Write *text*; *record* is True for an entry of a private request."""
        with self._io_lock:
            if self._fh is None:
                return
            try:
                from localm._log_digest import withhold_content
                allowed = _audit().diagnostics_allowed
                now = time.monotonic()
                if not text or now - self._asked >= 1.0:
                    self._asked = now
                    if not allowed():
                        self._delete()
                        return
                if record is True and not allowed(private_request=True):
                    return
                for entry in withhold_content([text]) if text else []:
                    _append_bounded(self._fh, (entry + "\n").encode("utf-8", "replace"))
                return
            except Exception as e:
                problem = getattr(e, "strerror", None) or type(e).__name__
                try:
                    self._delete()
                except OSError:
                    problem += "; the file is still there"
        logger.warning("bugreport: the last activity of this run is no longer kept for a "
                       "crash report (%s)", problem)

    def _delete(self) -> None:
        """Close and delete the file. Caller holds ``_io_lock``."""
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            fh.close()
        finally:
            Path(self.baseFilename).unlink(missing_ok=True)

    def remove(self, timeout: float = 2.0) -> bool:
        """``_delete``, waiting at most *timeout* seconds for a write that is under way.
        False when that write did not end in time."""
        if not self._io_lock.acquire(timeout=timeout):
            return False
        try:
            self._delete()
            return True
        finally:
            self._io_lock.release()


def start(path) -> None:
    """Keep the recent-activity entries, those there are and every later one, also in
    the file *path* (see ``_ActivityFile``), in place of the file started before. Raises
    OSError when it cannot be created."""
    old = _br._activity_file
    if old is not None:
        set_activity_sink(None)
        old.remove()
    _br._activity_file = new = _ActivityFile(path)
    set_activity_sink(new.keep)


def stop(path) -> None:
    """Stop keeping entries in the file *path* when this process does, and delete it.
    A file that cannot be deleted is named in a WARNING. Never raises."""
    mine: Optional[_ActivityFile] = _br._activity_file
    if mine is not None and mine.baseFilename == os.path.abspath(path):
        set_activity_sink(None)
        _br._activity_file = None
    else:
        mine = None
    try:
        if mine is None or not mine.remove():
            Path(path).unlink(missing_ok=True)
    except OSError as e:
        logger.warning("bugreport: the last activity of a run could not be deleted (%s): %s",
                       e.strerror, path)


def recheck() -> None:
    """Delete the file when diagnostics are no longer allowed, on its writer thread."""
    now = _br._activity_file
    if now is not None:
        now.keep("")
