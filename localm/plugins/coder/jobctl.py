# SPDX-License-Identifier: AGPL-3.0-or-later
"""The one path every surface takes to the coder's background shell jobs.

Jobs live in this process's :class:`~localm.plugins.coder.background.JobRegistry`.
:func:`start` starts one, :func:`list_jobs` and :func:`get` read them,
:func:`set_disposition` keeps one until the server stops or lets it stop with
its run, :func:`stop` stops one (``job.kill()``: the whole process tree),
:func:`release` ends a run (its jobs that are not kept stop), and :func:`ports`
samples the ports a job listens on (:mod:`.ports`).

A run that leases its jobs (:class:`Leases`, the ``/api/coder/jobs/lease``
stream) is released :data:`LEASE_GRACE_S` seconds after its last lease drops,
unless it leases again first.

Kept or not, every job stops on every server stop path: the registry's
``shutdown_all``, run by ``terminate_all_for_exit`` and at exit.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from . import background as bg
from . import ports as _ports

ANY = bg._ANY_OWNER
LEASE_GRACE_S = 10.0
# How often the keys that running jobs carry are checked (KeyWatch).
KEY_WATCH_S = 5.0
_OUTPUT_TAIL_MAX = 64_000


def start(argv: list | str, cwd: Path | str, *, owner: Optional[str],
          run_label: Optional[str] = None, env: Optional[dict] = None,
          principal: Optional[str] = None,
          key_hash: Optional[str] = None, key_cuts: Optional[int] = None,
          label: Optional[str] = None,
          disposition: str = "with_run") -> bg.ShellJob:
    """The job of :func:`launch`."""
    return launch(argv, cwd, owner=owner, run_label=run_label, env=env,
                  principal=principal, key_hash=key_hash, key_cuts=key_cuts, label=label,
                  disposition=disposition)[0]


def launch(argv: list | str, cwd: Path | str, *, owner: Optional[str],
           run_label: Optional[str] = None, env: Optional[dict] = None,
           principal: Optional[str] = None,
           key_hash: Optional[str] = None, key_cuts: Optional[int] = None,
           label: Optional[str] = None,
           disposition: str = "with_run") -> tuple[bg.ShellJob, dict]:
    """Start *argv* (already routed: an argument list, or the Windows shell
    route's command line) in *cwd* as a background shell job of *owner*.
    Returns ``(job, how)``.

    *label* is the command as written (default: *argv* joined). *principal*
    decides who may see it; *key_hash* is the keystore key that started it,
    whose revoke or expiry stops it (:func:`end_key_jobs`, :class:`KeyWatch`), as does
    a right it lost since *key_cuts* (``auth.cuts_at_start``).
    *disposition* is what the job does when its run ends (``with_run`` or
    ``keep``).

    When *owner* already has a running job of the same command in the same
    folder, that job is returned, nothing starts and ``how["duplicate"]`` is
    True. A job of the same command in the same folder that *owner* had kept
    and that has ended passes its keep on to the new one
    (``how["inherited_keep"]``).

    Raises :class:`~.background.JobCapacityError` at a cap, ValueError for a
    *cwd* that is not a folder or a *disposition* that is not one, and OSError
    when it cannot start."""
    if disposition not in bg.DISPOSITIONS:
        raise ValueError(f"disposition must be one of {', '.join(bg.DISPOSITIONS)}")
    folder = Path(cwd)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {folder}")
    if label is None:
        label = argv if isinstance(argv, str) else " ".join(str(a) for a in argv)
    reg = bg.get_registry()
    running, kept_before = _same_command(reg, owner, principal, str(folder), label)
    if running is not None:
        return running, {"duplicate": True, "inherited_keep": False}  # type: ignore[return-value]
    inherited = kept_before and disposition != "keep"
    if kept_before:
        disposition = "keep"

    def _make() -> bg.ShellJob:
        job = bg.ShellJob(argv, folder, label=label, env=env, owner=owner,
                          run_label=run_label)
        job.principal = principal
        job.key_hash, job.key_cuts = key_hash, key_cuts
        job.disposition = disposition
        return job

    job = reg.submit(_make, kind="shell", owner=owner)
    _ports.watch(job)
    if key_hash:
        key_watch.ensure()
    return job, {"duplicate": False, "inherited_keep": inherited}  # type: ignore[return-value]


def _same_command(reg, owner, principal, cwd: str, label: str):
    """``(running job, kept before)`` for the jobs of *label* in *cwd* started
    as *principal*: the one still running that *owner* started, or else a kept
    one any run started; and whether one of *owner*'s that ended was kept."""
    running = None
    kept = False
    for job_id in reg.ids(kind="shell"):
        job = reg.get(job_id)
        if (job is None or job.principal != principal
                or getattr(job, "cwd", None) != cwd or job.label != label):
            continue
        if job.state == "running":
            if job.owner == owner or (job.disposition == "keep" and running is None):
                running = job
        elif job.owner == owner and job.disposition == "keep":
            kept = True
    return running, kept


def get(job_id: str) -> Optional[bg.BackgroundJob]:
    return bg.get_registry().get(job_id)


def visible(job: bg.BackgroundJob, *, principal=ANY, owners=None) -> bool:
    """Whether a caller may see *job*: every caller when *principal* is ANY
    (the owner), else a job that caller started or one of its runs' jobs
    (*owners*)."""
    if principal is ANY:
        return True
    return job.principal == principal or (owners is not None and job.owner in owners)


def describe(job: bg.BackgroundJob, *, output_chars: int = 0) -> dict:
    """The record of *job* for a listing: its status plus owner and folder,
    and the last *output_chars* characters of its output."""
    st = job.status()
    st["owner"] = job.owner
    st["cwd"] = getattr(job, "cwd", None)
    st.setdefault("pid", getattr(job, "pid", None))
    output: Optional[Callable[[], tuple[str, str, int]]] = getattr(job, "output", None)
    if output_chars > 0 and output is not None:
        n = min(int(output_chars), _OUTPUT_TAIL_MAX)
        out, err, dropped = output()
        st["stdout"] = out[-n:]
        st["stderr"] = err[-n:]
        st["dropped_chars"] = dropped
    return st


def _unreadable(job: bg.BackgroundJob) -> dict:
    """The record of a job whose status could not be read: its id, command,
    owner and folder as far as they can be read, and state ``unreadable``. The
    error itself goes to the server's log, not into the record."""
    def _attr(name, default=None):
        try:
            return getattr(job, name, default)
        except Exception:                   # noqa: BLE001 - the record says unreadable
            return default
    started = _attr("started_at", 0.0)
    return {"id": str(_attr("id", "?")), "kind": "shell",
            "label": str(_attr("label", "") or ""), "state": "unreadable",
            "pid": None, "owner": _attr("owner"), "cwd": _attr("cwd"),
            "run_label": None, "disposition": _attr("disposition", "with_run"),
            "ports": [], "started_at": started if isinstance(started, (int, float)) else 0.0,
            "finished_at": None, "elapsed": 0.0, "result": None,
            "error": "its record could not be read; the server's log has the cause",
            "warnings": []}


def list_jobs(*, principal=ANY, owners=None, owner=ANY) -> list[dict]:
    """Every shell job a caller may see (see :func:`visible`), narrowed to
    one *owner* when given, oldest first. A job whose record cannot be read is
    listed with state ``unreadable`` (its error logged at WARNING); the others
    are listed as usual."""
    reg = bg.get_registry()
    jobs = [reg.get(i) for i in reg.ids(kind="shell")]
    out = []
    for j in jobs:
        if j is None or not visible(j, principal=principal, owners=owners) \
                or not (owner is ANY or j.owner == owner):
            continue
        try:
            out.append(describe(j))
        except Exception:                                   # noqa: BLE001
            from localm.debuglog import logger
            logger.warning("coder: the record of background job %s could not be "
                           "read", getattr(j, "id", "?"), exc_info=True)
            out.append(_unreadable(j))
    return sorted(out, key=lambda s: s.get("started_at") or 0.0)


def clear_finished(*, principal=ANY, owners=None) -> list[str]:
    """Take the shell jobs a caller may see (see :func:`visible`) that have
    ended out of the list. Running jobs stay. Returns the ids taken out."""
    return bg.get_registry().remove_finished(
        lambda j: j.kind == "shell" and visible(j, principal=principal, owners=owners))


def set_disposition(job_id: str, disposition: str) -> bg.BackgroundJob:
    """See :meth:`~.background.JobRegistry.set_disposition`."""
    return bg.get_registry().set_disposition(job_id, disposition)


def stop(job: bg.BackgroundJob) -> str:
    """Stop *job* and its process tree. Returns the outcome text."""
    return job.kill()


def release(owner: Optional[str], *, principal=ANY,
            kind: Optional[str] = None,
            include_kept: bool = False) -> list[tuple[str, str]]:
    """The run of *owner* ended: stop its jobs that are not kept (of *kind*
    only, when given; kept ones too with *include_kept*)."""
    from . import leftovers
    leftovers.settle(owner)
    leases.forget(owner)
    with _shared_lock:
        _shared.pop(owner, None)
    return bg.get_registry().release(owner, stop=lambda job: stop(job),
                                     principal=principal, kind=kind,
                                     include_kept=include_kept)


def end_key_jobs(key_hash: Optional[str]) -> list[tuple[str, str]]:
    """A keystore key was revoked or expired: stop every running job that key
    started through the jobs route, kept ones too (with None: every job any
    keystore key started). A job records the key it was started with
    (``job.key_hash``), whatever that key's scopes."""
    return _stop_jobs(lambda job: getattr(job, "key_hash", None) is not None
                      and key_hash in (None, job.key_hash))


def _stop_jobs(chosen) -> list[tuple[str, str]]:
    """Stop every running job for which *chosen* answers True."""
    from . import leftovers
    leftovers.settle()
    reg = bg.get_registry()
    out: list[tuple[str, str]] = []
    for job_id in reg.ids(kind="shell"):
        job = reg.get(job_id)
        if job is None or not job.active or not chosen(job):
            continue
        try:
            out.append((job.id, stop(job)))
        except Exception as e:        # noqa: BLE001 - returned as the outcome
            out.append((job.id, f"kill FAILED - {type(e).__name__}: {e}"))
    return out


def log_stopped(stopped: list[tuple[str, str]], why: str) -> None:
    """Log each ``(job id, outcome)`` of a stop: at INFO when the job and its
    tree were stopped, at WARNING when its kill failed or its tree was not
    proven gone ("killed; ..."), at DEBUG when it had ended already."""
    from localm.debuglog import logger
    for job_id, outcome in stopped:
        if outcome.startswith("kill FAILED"):
            logger.warning("coder: background job %s (%s) could not be stopped: %s",
                           job_id, why, outcome)
        elif outcome.startswith("killed; "):
            logger.warning("coder: background job %s (%s) was stopped, but %s",
                           job_id, why, outcome[len("killed; "):])
        elif outcome.startswith("already"):
            logger.debug("coder: background job %s (%s) had ended already: %s",
                         job_id, why, outcome)
        else:
            logger.info("coder: stopped background job %s (%s): %s", job_id, why, outcome)


class KeyWatch:
    """While a running job carries a keystore key, check every
    :data:`KEY_WATCH_S` seconds that its key is still live and lost no
    right (``auth.key_hash_live_checked``, the check the coder's session key watch
    uses) and stop the jobs of a key that was revoked in another process,
    expired or lost a right. A keystore that cannot be read stops nothing; the first such check
    of an outage is logged at WARNING."""

    def __init__(self, interval: Optional[float] = None) -> None:
        self.interval = KEY_WATCH_S if interval is None else interval
        self._lock = threading.Lock()
        self._running = False
        self._unreadable = False

    def check(self) -> list[tuple[str, str]]:
        """One check of every key a running job carries. Returns what it
        stopped."""
        from localm import auth
        reg = bg.get_registry()
        lost: set = set()
        for job_id in reg.ids(kind="shell"):
            job = reg.get(job_id)
            if job is None or not job.active or not getattr(job, "key_hash", None):
                continue
            live = auth.key_hash_live_checked(job.key_hash, getattr(job, "key_cuts", None))
            if live is None:
                if not self._unreadable:
                    self._unreadable = True
                    from localm.debuglog import logger
                    logger.warning("coder: the keystore could not be read, so the "
                                   "keys of running background jobs are not checked "
                                   "until it can be read again")
                return []
            self._unreadable = False
            if not live:
                lost.add(job_id)
        stopped = _stop_jobs(lambda job: job.id in lost) if lost else []
        log_stopped(stopped, "its key was revoked, expired or lost a right")
        return stopped

    def _carried(self) -> bool:
        reg = bg.get_registry()
        return any(getattr(reg.get(i), "key_hash", None)
                   and getattr(reg.get(i), "active", False)
                   for i in reg.ids(kind="shell"))

    def ensure(self) -> None:
        """Start the watch thread unless it runs; it ends when no active job
        carries a key."""
        with self._lock:
            if self._running:
                return
            self._running = True

        def _run() -> None:
            import time
            while True:
                time.sleep(self.interval)
                try:
                    self.check()
                except Exception:
                    from localm.debuglog import logger
                    logger.warning("coder: checking the keys of background jobs "
                                   "failed", exc_info=True)
                with self._lock:
                    if not self._carried():
                        self._running = False
                        return

        try:
            threading.Thread(target=_run, name="coder-job-key-watch", daemon=True).start()
        except Exception:
            with self._lock:
                self._running = False
            from localm.debuglog import logger
            logger.warning("coder: could not start the job key watch; a revoked "
                           "key's jobs stop only on an in-process revoke",
                           exc_info=True)


key_watch = KeyWatch()


def ports(job: bg.BackgroundJob) -> list[dict]:
    """Sample the ports *job* listens on now; returns the counted ones."""
    return _ports.sample_now(job)


_shared: dict = {}
_shared_lock = threading.Lock()


def share(owner: Optional[str], job_id: str) -> None:
    """Let the run *owner* check and stop the kept job *job_id* of another run,
    which a start of the same command returned to it."""
    with _shared_lock:
        _shared.setdefault(owner, set()).add(job_id)


def shared_with(owner: Optional[str], job_id: str) -> bool:
    """Whether :func:`share` gave the run *owner* the job *job_id*."""
    with _shared_lock:
        return job_id in _shared.get(owner, ())


def server_running() -> bool:
    """Whether this process serves a localm server now (portmux.run_server),
    so a job kept here runs until that server stops. A CLI run, ``localm mcp``
    on stdio and every other process answer False: their jobs stop when they
    exit."""
    import sys
    portmux = sys.modules.get("localm.portmux")
    return bool(getattr(portmux, "_active_runs", 0))


class LocalJobs:
    """The jobs of a run kept in this process (:func:`launch` and the rest of
    this module). A GUI session's jobs live here in the server; a CLI run that
    is not attached to a localm server keeps its jobs here, in its own process,
    where they stop when the run ends. :class:`.jobs_remote.RemoteJobs` has the
    same methods for a CLI run whose jobs the server keeps."""

    remote = False
    where = "this process"

    def __init__(self, *, keeps: Optional[bool] = None,
                 why: Optional[str] = None) -> None:
        # *keeps*: whether a job here can outlive its run; None decides by
        # whether this process serves a localm server (server_running). *why*
        # says why a run keeps its jobs here when they cannot outlive it.
        self._keeps = keeps
        self.why = why
        self.noted = False

    @property
    def keeps(self) -> bool:
        return server_running() if self._keeps is None else self._keeps

    def start(self, argv, cwd, *, label: str, env: Optional[dict],
              owner: Optional[str], disposition: str = "with_run"):
        """``(job, how)``; see :func:`launch`."""
        return launch(argv, cwd, owner=owner, env=env, label=label,
                      disposition=disposition)

    def get(self, job_id: str, *, sample_ports: bool = False):
        """The job *job_id* of any kind, or None. With *sample_ports* a
        running shell job's ports are sampled first."""
        job = get(job_id)
        if job is not None and sample_ports and job.kind == "shell" and job.active:
            try:
                ports(job)
            except Exception:
                from localm.debuglog import logger
                logger.warning("coder: sampling the ports of %s failed", job_id,
                               exc_info=True)
        return job

    def ids(self) -> list:
        return bg.get_registry().ids()

    def list(self, owner) -> list[dict]:
        """The shell jobs of *owner*, oldest first (:func:`describe`)."""
        return list_jobs(owner=owner)

    def set_disposition(self, job_id: str, disposition: str) -> None:
        set_disposition(job_id, disposition)

    def stop(self, job) -> str:
        return stop(job)

    def release(self, owner, *, keep_lease: bool = False) -> list[tuple[str, str]]:
        """Stop *owner*'s jobs that are not kept. No lease is held here, so
        *keep_lease* changes nothing."""
        return release(owner, kind="shell")

    def close(self) -> None:
        """Nothing is held open for jobs kept in this process."""


local_jobs = LocalJobs()


def host_of(agent):
    """The job host of *agent* (``agent.job_host``), or :data:`local_jobs`."""
    host = getattr(agent, "job_host", None)
    return host if host is not None else local_jobs


class Leases:
    """Open lease streams per owner. When the last one of an owner closes,
    that owner is released after *grace* seconds unless a lease opens
    again."""

    def __init__(self, grace: float = LEASE_GRACE_S) -> None:
        self.grace = grace
        self._open: dict = {}
        self._timers: dict = {}
        self._lock = threading.Lock()

    def opened(self, owner: Optional[str], principal=ANY) -> None:
        with self._lock:
            self._open[owner] = self._open.get(owner, 0) + 1
            timer = self._timers.pop(owner, None)
        if timer is not None:
            timer.cancel()

    def closed(self, owner: Optional[str], principal=ANY) -> None:
        with self._lock:
            count = self._open.get(owner, 0) - 1
            if count > 0:
                self._open[owner] = count
                return
            self._open.pop(owner, None)
            old = self._timers.pop(owner, None)
            timer = threading.Timer(self.grace, self._lapse, args=(owner, principal))
            timer.daemon = True
            self._timers[owner] = timer
        if old is not None:
            old.cancel()
        timer.start()

    def _lapse(self, owner: Optional[str], principal) -> None:
        with self._lock:
            if self._open.get(owner):
                return
            self._timers.pop(owner, None)
        try:
            log_stopped(release(owner, principal=principal),
                        f"the lease of run {owner} lapsed")
        except Exception:
            from localm.debuglog import logger
            logger.warning("coder: releasing the jobs of a lapsed lease failed",
                           exc_info=True)

    def forget(self, owner: Optional[str]) -> None:
        """Drop a pending lapse of *owner* (it was released already)."""
        with self._lock:
            timer = self._timers.pop(owner, None)
        if timer is not None:
            timer.cancel()

    def pending(self) -> list:
        with self._lock:
            return list(self._timers)


leases = Leases()
