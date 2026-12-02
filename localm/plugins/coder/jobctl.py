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
          key_hash: Optional[str] = None) -> bg.ShellJob:
    """Start *argv* (already routed: an argument list, or the Windows shell
    route's command line) in *cwd* as a background shell job of *owner*.
    *principal* decides who may see it; *key_hash* is the keystore key that
    started it, whose revoke or expiry stops it (:func:`end_key_jobs`,
    :class:`KeyWatch`). Raises :class:`~.background.JobCapacityError` at a cap,
    ValueError for a *cwd* that is not a folder, and OSError when it cannot
    start."""
    folder = Path(cwd)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {folder}")
    label = argv if isinstance(argv, str) else " ".join(str(a) for a in argv)

    def _make() -> bg.ShellJob:
        job = bg.ShellJob(argv, folder, label=label, env=env, owner=owner,
                          run_label=run_label)
        job.principal = principal
        job.key_hash = key_hash
        return job

    job = bg.get_registry().submit(_make, kind="shell", owner=owner)
    _ports.watch(job)
    if key_hash:
        key_watch.ensure()
    return job  # type: ignore[return-value]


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


def list_jobs(*, principal=ANY, owners=None, owner=ANY) -> list[dict]:
    """Every shell job a caller may see (see :func:`visible`), narrowed to
    one *owner* when given, oldest first."""
    reg = bg.get_registry()
    jobs = [reg.get(i) for i in reg.ids(kind="shell")]
    out = [describe(j) for j in jobs
           if j is not None and visible(j, principal=principal, owners=owners)
           and (owner is ANY or j.owner == owner)]
    return sorted(out, key=lambda s: s["started_at"])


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
    leases.forget(owner)
    return bg.get_registry().release(owner, stop=lambda job: stop(job),
                                     principal=principal, kind=kind,
                                     include_kept=include_kept)


def end_key_jobs(key_hash: Optional[str]) -> list[tuple[str, str]]:
    """A keystore key was revoked or expired: stop every running job that key
    started through the jobs route, kept ones too (with None: every job any
    keystore key started). A job records the key it was started with
    (``job.key_hash``), whatever that key's scopes."""
    reg = bg.get_registry()
    out: list[tuple[str, str]] = []
    for job_id in reg.ids(kind="shell"):
        job = reg.get(job_id)
        held = getattr(job, "key_hash", None)
        if (job is None or job.state != "running" or held is None
                or (key_hash is not None and held != key_hash)):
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
    :data:`KEY_WATCH_S` seconds that its key is still live
    (``auth.key_hash_live_checked``, the check the coder's session key watch
    uses) and stop the jobs of a key that was revoked in another process or
    expired. A keystore that cannot be read stops nothing; the first such check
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
        hashes = set()
        for job_id in reg.ids(kind="shell"):
            job = reg.get(job_id)
            held = getattr(job, "key_hash", None)
            if job is not None and job.state == "running" and held:
                hashes.add(held)
        stopped: list[tuple[str, str]] = []
        for key_hash in sorted(hashes):
            live = auth.key_hash_live_checked(key_hash)
            if live is None:
                if not self._unreadable:
                    self._unreadable = True
                    from localm.debuglog import logger
                    logger.warning("coder: the keystore could not be read, so the "
                                   "keys of running background jobs are not checked "
                                   "until it can be read again")
                return stopped
            self._unreadable = False
            if not live:
                done = end_key_jobs(key_hash)
                log_stopped(done, "its key was revoked or expired")
                stopped.extend(done)
        return stopped

    def _carried(self) -> bool:
        reg = bg.get_registry()
        return any(getattr(reg.get(i), "key_hash", None)
                   and getattr(reg.get(i), "state", "") == "running"
                   for i in reg.ids(kind="shell"))

    def ensure(self) -> None:
        """Start the watch thread unless it runs; it ends when no running job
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
