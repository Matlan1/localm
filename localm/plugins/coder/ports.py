# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which ports a coder background shell job listens on.

A sample reads the LISTEN sockets of the job's process tree with psutil; those
ports are proven to be the job's. Addresses the job printed (``http://host:port``,
``localhost:5173``, ``port 8000``) that psutil did not report, or every printed
address when psutil is not installed, count when a loopback connect to them
succeeds; they are marked not proven, because another program may hold the port.
Those probes are bounded per sample by count and time, and a port that did not
answer is not probed again for a while (:func:`observe`).

A port counts after two samples in a row show it, and stops counting after two
samples in a row miss it. Each change is recorded on ``job.ports`` and sent to
every listener added with :func:`add_listener` as a ``job_port`` event.

Samples are taken :data:`SCHEDULE_S` seconds after the job started, then every
:data:`REPEAT_S` seconds while it or something it started runs, by one daemon thread, and whenever
:func:`sample_now` is called.
"""

from __future__ import annotations

import re
import socket
import threading
import time
from typing import Any, Callable, Optional

SCHEDULE_S = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0)
REPEAT_S = 30.0
_CONNECT_TIMEOUT_S = 0.3
_OUTPUT_TAIL_CHARS = 16_000
_MAX_PORTS = 32
# Printed ports probed per sample, the time one sample may spend probing, how
# long a port that did not answer is not probed again, and how long one that
# answered counts without a probe.
MAX_PROBES = 8
PROBE_BUDGET_S = 1.0
CLOSED_TTL_S = 30.0
ANSWERED_TTL_S = 10.0

_URL_RE = re.compile(
    r"\bhttps?://(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1?\]|\[::\])(?::(\d{1,5}))?",
    re.IGNORECASE)
_HOSTPORT_RE = re.compile(r"\b(localhost|127\.0\.0\.1|0\.0\.0\.0):(\d{1,5})\b",
                          re.IGNORECASE)
_PORT_WORD_RE = re.compile(r"\bport\s+(\d{1,5})\b", re.IGNORECASE)

_LOOPBACK = {"127.0.0.1", "::1", "0.0.0.0", "::", "localhost", ""}

_listeners: list[Callable[[object, dict], None]] = []
_listeners_lock = threading.Lock()


def add_listener(fn: Callable[[object, dict], None]) -> None:
    """Call ``fn(job, event)`` for every ``job_port`` event."""
    with _listeners_lock:
        if fn not in _listeners:
            _listeners.append(fn)


def remove_listener(fn: Callable[[object, dict], None]) -> None:
    with _listeners_lock:
        if fn in _listeners:
            _listeners.remove(fn)


def _emit(job, event: dict) -> None:
    with _listeners_lock:
        listeners = list(_listeners)
    for fn in listeners:
        try:
            fn(job, event)
        except Exception:
            from localm.debuglog import logger
            logger.warning("coder: a job_port listener failed", exc_info=True)


def _valid_port(text) -> Optional[int]:
    try:
        port = int(text)
    except (TypeError, ValueError):
        return None
    return port if 0 < port < 65536 else None


def psutil_listening(pid: int) -> Optional[set[tuple[str, int]]]:
    """``{(host, port)}`` of the LISTEN sockets of *pid* and every process
    below it, or None when psutil is not installed or the tree cannot be
    read."""
    try:
        import psutil
    except Exception:
        return None
    try:
        root = psutil.Process(pid)
        tree = [root, *root.children(recursive=True)]
    except Exception:
        return None
    found: set[tuple[str, int]] = set()
    for proc in tree:
        try:
            reader = getattr(proc, "net_connections", None) or proc.connections
            conns = reader(kind="inet")
        except Exception:
            continue
        for c in conns:
            if c.status == psutil.CONN_LISTEN and c.laddr:
                port = _valid_port(c.laddr.port)
                if port is not None:
                    found.add((str(c.laddr.ip), port))
    return found


def ports_in_output(text: str) -> set:
    """``{(host, port)}`` of the local addresses written in *text*."""
    found: set = set()
    for m in _URL_RE.finditer(text):
        port = _valid_port(m.group(2)) if m.group(2) else None
        if port is not None:
            found.add((m.group(1).strip("[]").lower(), port))
    for m in _HOSTPORT_RE.finditer(text):
        port = _valid_port(m.group(2))
        if port is not None:
            found.add((m.group(1).lower(), port))
    for m in _PORT_WORD_RE.finditer(text):
        port = _valid_port(m.group(1))
        if port is not None:
            found.add(("", port))
    return found


def loopback_answers(port: int, timeout: float = _CONNECT_TIMEOUT_S) -> str:
    """The loopback address a TCP connect to *port* succeeds on (``127.0.0.1``
    or ``::1``, tried in that order), or ``""`` when neither answers."""
    for host in ("127.0.0.1", "::1"):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return host
        except OSError:
            continue
    return ""


def url_for(host: str, port: int) -> str:
    """The address of a server bound to *host*: the loopback address it is
    bound to, never the name ``localhost``, which Windows may resolve to ``::1``
    first. A wildcard bind (``0.0.0.0``, ``::``) and an unknown host are
    reached on loopback: ``127.0.0.1`` for the IPv4 ones, ``[::1]`` for ``::``."""
    if host in ("::1", "::"):
        return f"http://[::1]:{port}"
    if host in _LOOPBACK:
        return f"http://127.0.0.1:{port}"
    if ":" in host:
        return f"http://[{host}]:{port}"
    return f"http://{host}:{port}"


def observe(job: Any, memo: Optional[dict] = None) -> dict:
    """One sample of *job*: ``{port: (host, proven)}``.

    At most :data:`MAX_PROBES` printed ports are probed per sample, within
    :data:`PROBE_BUDGET_S` seconds. *memo* (``{port: (answering loopback host or "", when)}``, kept
    by the caller between samples) holds the probe results: a port that did
    not answer is not probed again for :data:`CLOSED_TTL_S` seconds, and one
    that answered counts without a probe for :data:`ANSWERED_TTL_S` seconds,
    so the probes of the next samples reach the ports not probed yet."""
    seen: dict = {}
    proven = [psutil_listening(pid) or set() for pid in getattr(job, "pids", None) or [job.pid]]
    for host, port in sorted(set().union(*proven)):
        if port not in seen or seen[port][0] not in _LOOPBACK:
            seen[port] = (host, True)
    output: Optional[Callable[[], tuple[str, str, int]]] = getattr(job, "output", None)
    if output is not None:
        memo = {} if memo is None else memo
        out, err, _dropped = output()
        text = out[-_OUTPUT_TAIL_CHARS:] + "\n" + err[-_OUTPUT_TAIL_CHARS:]
        now = time.monotonic()
        deadline = now + PROBE_BUDGET_S
        probes = 0
        for host, port in sorted(ports_in_output(text), key=lambda hp: (hp[1], hp[0])):
            if port in seen or (host and host not in _LOOPBACK):
                continue
            answered, when = memo.get(port, (False, None))
            if when is not None:
                if answered and now - when < ANSWERED_TTL_S:
                    seen[port] = (answered if isinstance(answered, str) else "127.0.0.1",
                                  False)
                    continue
                if not answered and now - when < CLOSED_TTL_S:
                    continue
            if probes >= MAX_PROBES or time.monotonic() >= deadline:
                continue
            probes += 1
            answered = loopback_answers(port)
            memo[port] = (answered, time.monotonic())
            if answered:
                seen[port] = (answered, False)
    return dict(list(seen.items())[:_MAX_PORTS])


class _Track:
    """The two-sample state of one job."""

    def __init__(self, job) -> None:
        self.job = job
        self.lock = threading.Lock()
        self.streak: dict[int, int] = {}
        self.misses: dict[int, int] = {}
        self.counted: dict[int, dict] = {}
        self.memo: dict[int, tuple[str, float]] = {}
        self.next_index = 0

    def due_at(self) -> float:
        start = self.job.started_at
        if self.next_index < len(SCHEDULE_S):
            return start + SCHEDULE_S[self.next_index]
        return start + SCHEDULE_S[-1] + REPEAT_S * (self.next_index - len(SCHEDULE_S) + 1)

    def sample(self) -> list[dict]:
        """Take one sample and return the events it produced. The probes run
        outside the state lock; their result is applied under it."""
        seen = observe(self.job, self.memo)
        with self.lock:
            events: list[dict] = []
            for port, (host, proven) in seen.items():
                self.misses.pop(port, None)
                self.streak[port] = self.streak.get(port, 0) + 1
                entry = {"port": port, "host": host, "url": url_for(host, port),
                         "proven": proven}
                if port not in self.counted and self.streak[port] >= 2:
                    self.counted[port] = entry
                    events.append({"type": "job_port", "job_id": self.job.id,
                                   "open": True, **entry})
                elif port in self.counted and self.counted[port]["proven"] != proven \
                        and proven:
                    self.counted[port] = entry
            for port in set(self.streak) | set(self.counted):
                if port in seen:
                    continue
                self.streak.pop(port, None)
                if port in self.counted:
                    self.misses[port] = self.misses.get(port, 0) + 1
                    if self.misses[port] >= 2:
                        gone = self.counted.pop(port)
                        self.misses.pop(port, None)
                        events.append({"type": "job_port", "job_id": self.job.id,
                                       "open": False, **gone})
            for port in list(self.misses):
                if port not in self.counted:
                    self.misses.pop(port, None)
            with self.job._lock:
                self.job.ports = [dict(e) for _p, e in sorted(self.counted.items())]
        return events


class Sampler:
    """Samples every watched job on the schedule, on one daemon thread."""

    def __init__(self) -> None:
        self._tracks: dict[str, _Track] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def watch(self, job) -> None:
        """Start sampling *job*, an active shell job."""
        if getattr(job, "kind", "") != "shell":
            return
        with self._lock:
            if job.id in self._tracks:
                return
            self._tracks[job.id] = _Track(job)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="coder-port-sampler",
                                                daemon=True)
                self._thread.start()
        self._wake.set()

    def watched(self) -> list[str]:
        with self._lock:
            return list(self._tracks)

    def sample_now(self, job) -> list[dict]:
        """Sample *job* now, outside the schedule. Returns its counted ports."""
        with self._lock:
            track = self._tracks.get(job.id)
        if track is None:
            if getattr(job, "kind", "") != "shell" or not job.active:
                return [dict(p) for p in getattr(job, "ports", [])]
            self.watch(job)
            with self._lock:
                track = self._tracks[job.id]
        if job.active:
            for event in track.sample():
                _emit(job, event)
        return [dict(p) for p in job.ports]

    def _run(self) -> None:
        while True:
            now = time.time()
            with self._lock:
                for job_id, track in list(self._tracks.items()):
                    if not track.job.active:
                        del self._tracks[job_id]
                due = [t for t in self._tracks.values() if t.due_at() <= now]
                if not self._tracks:
                    self._thread = None
                    return
            for track in due:
                while track.due_at() <= now:
                    track.next_index += 1
                try:
                    events = track.sample()
                except Exception:
                    from localm.debuglog import logger
                    logger.warning("coder: sampling the ports of %s failed",
                                   track.job.id, exc_info=True)
                    continue
                for event in events:
                    _emit(track.job, event)
            with self._lock:
                upcoming = [t.due_at() for t in self._tracks.values()]
            wait = max(0.05, min(upcoming, default=time.time() + REPEAT_S) - time.time())
            self._wake.wait(min(wait, REPEAT_S))
            self._wake.clear()


_sampler: Optional[Sampler] = None
_sampler_lock = threading.Lock()


def get_sampler() -> Sampler:
    """The process-wide sampler, created on first use."""
    global _sampler
    with _sampler_lock:
        if _sampler is None:
            _sampler = Sampler()
        return _sampler


def watch(job) -> None:
    get_sampler().watch(job)


def sample_now(job) -> list[dict]:
    return get_sampler().sample_now(job)
