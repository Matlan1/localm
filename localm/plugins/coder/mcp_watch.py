# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ends what the coder's MCP servers started when the coder is killed outright.

A coder that exits stops its MCP servers itself. A killed one runs no code, so
one small process per coder process is told, over its standard input, which
processes each server has started. When that pipe closes, because the coder has
ended in any way, it ends what is still running of them, by the rules of
:class:`localm.procs.Descendants`.

Lines on standard input, ``start`` as :func:`localm.procs.key_of` gives it:

- ``root <pid> <start> <session>``: a server process;
- ``member <root pid> <pid> <start>``: a process below that server;
- ``gone <root pid>``: the coder has ended that server's processes itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

from localm import procs
from localm.debuglog import logger

from .proc_tail import StderrTail


def _new_group_kwargs() -> dict:
    """Popen arguments that keep the watcher out of the console signals and the
    process group of the coder, with no console window."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW
                | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


class Watcher:
    """The coder's side of the watcher process, started with the first server.
    A watcher that cannot be started or written to is logged at WARNING and the
    servers run without one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._tail: StderrTail | None = None
        self._told: dict[int, set] = {}

    def _write(self, line: str) -> None:
        """Send *line*. Caller must hold ``_lock``."""
        try:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = subprocess.Popen(
                    [sys.executable, "-P", "-m", "localm.plugins.coder.mcp_watch"],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE, text=True, encoding="utf-8",
                    **_new_group_kwargs())
                self._tail = StderrTail(self._proc)
                self._told = {}
            assert self._proc.stdin is not None
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as e:
            tail = self._tail.tail() if self._tail else ""
            logger.warning("coder: the MCP process watcher is not running (%s), so what a "
                           "server started may outlive a killed coder. %s", e, tail)

    def report(self, tree: procs.Descendants) -> None:
        """Tell the watcher the server of *tree* and every member not told yet."""
        pid, start = tree.root
        with self._lock:
            if self._proc is None or pid not in self._told:
                self._write(f"root {pid} {start} {tree.session}")
                self._told.setdefault(pid, set())
            told = self._told.setdefault(pid, set())
            for key in tree.members - told - {tree.root}:
                self._write(f"member {pid} {key[0]} {key[1]}")
                told.add(key)

    def forget(self, root_pid: int) -> None:
        """Tell the watcher that the server *root_pid* and its processes are dealt with."""
        with self._lock:
            if self._told.pop(root_pid, None) is not None:
                self._write(f"gone {root_pid}")

    def close(self) -> None:
        """Close the watcher's input, which ends what it was not told to forget,
        and wait for it."""
        with self._lock:
            proc, self._proc, self._told = self._proc, None, {}
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            logger.warning("coder: the MCP process watcher did not end: %s", e)


WATCHER = Watcher()


def read_trees(lines) -> dict[int, procs.Descendants]:
    """The servers and members *lines* name and do not say are gone, by root pid."""
    trees: dict[int, procs.Descendants] = {}
    for line in lines:
        words = line.split()
        try:
            if words[0] == "root":
                trees[int(words[1])] = procs.Descendants(
                    (int(words[1]), words[2]), session=int(words[3]))
            elif words[0] == "member":
                tree = trees.get(int(words[1]))
                if tree is not None:
                    tree.members.add((int(words[2]), words[3]))
            elif words[0] == "gone":
                trees.pop(int(words[1]), None)
        except (IndexError, ValueError):
            print(f"mcp watcher: line not understood: {line!r}", file=sys.stderr)
    return trees


def main() -> int:
    if sys.platform != "win32":
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    sys.stdin.reconfigure(encoding="utf-8")   # type: ignore[union-attr]
    failed = 0
    for tree in read_trees(iter(sys.stdin.readline, "")).values():
        try:
            tree.refresh()
            tree.end()
        except OSError as e:
            print(f"mcp watcher: server {tree.root[0]}: {e}", file=sys.stderr)
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
