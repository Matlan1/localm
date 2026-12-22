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
        # The trees to watch over, by root pid, and what the running watcher
        # has been told of each.
        self._trees: dict[int, procs.Descendants] = {}
        self._told: dict[int, set] = {}
        # The labels not yet dealt with, each with (pid, start, session) of the
        # first process that got it.
        self._labels: dict[str, tuple] = {}

    def _write(self, line: str) -> bool:
        """Send *line* to the running watcher. Caller must hold ``_lock``."""
        proc = self._proc
        try:
            assert proc is not None and proc.stdin is not None
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            return True
        except (OSError, ValueError) as e:
            self._failed(e)
            self._proc = None
            return False

    def _failed(self, error: Exception) -> None:
        logger.warning("coder: the MCP process watcher is not running (%s), so what a "
                       "server started may outlive a killed coder. %s", error,
                       self._tail.tail() if self._tail else "")

    def _tell(self, tree: procs.Descendants) -> bool:
        """Send what the watcher has not been told of *tree*. Caller must hold
        ``_lock``."""
        pid, start = tree.root
        if pid not in self._told:
            if not self._write(f"root {pid} {start} {tree.session}"):
                return False
            self._told[pid] = set()
        for key in set(tuple(tree.members)) - self._told[pid] - {tree.root}:
            if not self._write(f"member {pid} {key[0]} {key[1]}"):
                return False
            self._told[pid].add(key)
        return True

    def _ensure(self) -> bool:
        """Start a watcher unless one runs, and tell a new one every tree.
        Caller must hold ``_lock``."""
        if self._proc is not None:
            if self._proc.poll() is None:
                return True
            logger.warning("coder: the MCP process watcher ended (exit code %s); starting "
                           "another", self._proc.poll())
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-P", "-m", "localm.plugins.coder.mcp_watch"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", **_new_group_kwargs())
        except OSError as e:
            self._proc = None
            self._failed(e)
            return False
        self._tail = StderrTail(self._proc)
        self._told = {}
        return (all(self._write(f"label {label} {pid} {start} {session}")
                    for label, (pid, start, session) in self._labels.items())
                and all(self._tell(tree) for tree in list(self._trees.values())))

    def label(self, label: str, root: tuple) -> None:
        """Tell the watcher that programs carrying *label* are to be ended too,
        *root* being the first that got it."""
        with self._lock:
            if label in self._labels:
                return
            self._labels[label] = root
            running = self._proc is not None and self._proc.poll() is None
            if self._ensure() and running:
                self._write(f"label {label} {root[0]} {root[1]} {root[2]}")

    def done(self, label: str) -> None:
        """Tell the watcher that the programs carrying *label* are dealt with."""
        with self._lock:
            if self._labels.pop(label, None) is None:
                return
            if self._proc is not None and self._proc.poll() is None:
                self._write(f"done {label}")

    def report(self, tree: procs.Descendants) -> None:
        """Tell the watcher the server of *tree* and every member not told yet. A
        closed tree is not reported."""
        with self._lock:
            if tree.closed:
                return
            self._trees[tree.root[0]] = tree
            if self._ensure():
                self._tell(tree)

    def forget(self, root_pid: int) -> None:
        """Tell the watcher that the server *root_pid* and its processes are dealt with."""
        with self._lock:
            if self._trees.pop(root_pid, None) is None:
                return
            told = self._told.pop(root_pid, None) is not None
            if self._proc is not None and self._proc.poll() is None:
                if told:
                    self._write(f"gone {root_pid}")
            elif self._trees:
                self._ensure()

    def close(self) -> None:
        """Close the watcher's input, which ends what it was not told to forget,
        and wait for it."""
        with self._lock:
            proc, self._proc, self._told, self._trees, self._labels = self._proc, None, {}, {}, {}
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            logger.warning("coder: the MCP process watcher did not end: %s", e)


WATCHER = Watcher()


def read_trees(lines) -> tuple:
    """``(trees, labels)`` that *lines* name and do not say are dealt with: the
    servers and their members by root pid, and ``(pid, start, session)`` of each
    label's first process."""
    trees: dict[int, procs.Descendants] = {}
    labels: dict[str, tuple] = {}
    for line in lines:
        words = line.split()
        try:
            if words[0] == "root":
                trees[int(words[1])] = procs.Descendants(
                    (int(words[1]), words[2]), session=int(words[3]))
            elif words[0] == "member":
                tree = trees.get(int(words[1]))
                if tree is not None:
                    tree.add((int(words[2]), words[3]))
            elif words[0] == "gone":
                gone = trees.pop(int(words[1]), None)
                if gone is not None:
                    gone.close()
            elif words[0] == "label":
                labels[words[1]] = (int(words[2]), words[3], int(words[4]))
            elif words[0] == "done":
                labels.pop(words[1], None)
        except (IndexError, ValueError):
            print(f"mcp watcher: line not understood: {line!r}", file=sys.stderr)
    return trees, labels


def main() -> int:
    if sys.platform != "win32":
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    sys.stdin.reconfigure(encoding="utf-8")   # type: ignore[union-attr]
    failed = 0
    trees, labels = read_trees(iter(sys.stdin.readline, ""))
    for tree in trees.values():
        try:
            tree.refresh()
            tree.end()
        except OSError as e:
            print(f"mcp watcher: server {tree.root[0]}: {e}", file=sys.stderr)
            failed = 1
    if labels:
        try:
            procs.end_labelled(labels)
        except OSError as e:
            print(f"mcp watcher: {e}", file=sys.stderr)
            failed += 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
