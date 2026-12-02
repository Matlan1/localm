# SPDX-License-Identifier: AGPL-3.0-or-later
"""Name the thread that creates a folder in a test's own tmp_path although it was
started before the test began.

A background thread left running by an earlier test (a reader, a watcher, a job,
a server handler) resolves the data folder when it works, so it creates folders in
whichever test's home is patched in at that moment. That turns up as a
``FileExistsError`` in a fixture that makes ``<tmp_path>/.localm/models`` or as an
extra ``.localm`` entry in a folder a test enumerates.

``LeakedWriterWatch`` records every folder creation under one root from a thread
that was already alive when the watch started, with the thread's name and stack.
``leaked_writer_guard`` is the autouse fixture that fails the test with that record.
A test file opts in by importing the fixture.
"""

from __future__ import annotations

import os
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path

import pytest


@dataclass(frozen=True)
class LeakedWrite:
    thread: str
    path: str
    stack: str


class LeakedWriterWatch:
    """While active, record folder creations under *root* made by a thread that was
    alive when the watch started. Folder creations by the thread that started the
    watch and by threads started later are not recorded."""

    def __init__(self, root: Path) -> None:
        self.root = os.path.normcase(os.path.abspath(root))
        self.hits: list[LeakedWrite] = []
        self._lock = threading.Lock()
        self._owner = threading.get_ident()
        self._older: set[int] = set()
        self._real_mkdir = os.mkdir

    def _under_root(self, path) -> bool:
        try:
            full = os.path.normcase(os.path.abspath(os.fspath(path)))
        except (TypeError, ValueError):
            return False
        return full == self.root or full.startswith(self.root + os.sep)

    def _mkdir(self, path, *args, **kwargs):
        ident = threading.get_ident()
        if ident != self._owner and ident in self._older and self._under_root(path):
            stack = "".join(traceback.format_stack(limit=18)[:-1])
            with self._lock:
                self.hits.append(LeakedWrite(threading.current_thread().name,
                                             os.fspath(path), stack))
        return self._real_mkdir(path, *args, **kwargs)

    def __enter__(self) -> LeakedWriterWatch:
        self._older = {t.ident for t in threading.enumerate()
                       if t.ident is not None and t.ident != self._owner}
        os.mkdir = self._mkdir
        return self

    def __exit__(self, *exc) -> None:
        os.mkdir = self._real_mkdir

    def report(self) -> str:
        return "\n".join(
            f"thread {h.thread!r} created {h.path} after its test had ended:\n{h.stack}"
            for h in self.hits)


@pytest.fixture(autouse=True)
def leaked_writer_guard(tmp_path):
    """Fail the test when a thread an earlier test left running creates a folder in
    this test's tmp_path, naming the thread and its stack."""
    with LeakedWriterWatch(tmp_path) as watch:
        yield watch
    if watch.hits:
        pytest.fail("a thread from an earlier test wrote into this test's folder:\n"
                    + watch.report(), pytrace=False)
