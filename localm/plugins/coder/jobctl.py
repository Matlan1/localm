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
_OUTPUT_TAIL_MAX = 64_000


def start(argv: list | str, cwd: Path | str, *, owner: Optional[str],
          run_label: Optional[str] = None, env: Optional[dict] = None,
          principal: Optional[str] = None) -> bg.ShellJob:
    """Start *argv* (already routed: an argument list, or the Windows shell
    route's command line) in *cwd* as a background shell job of *owner*.
    Raises :class:`~.background.JobCapacityError` at a cap, ValueError for a
    *cwd* that is not a folder, and OSError when it cannot start."""
    folder = Path(cwd)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {folder}")
    label = argv if isinstance(argv, str) else " ".join(str(a) for a in argv)

    def _make() -> bg.ShellJob:
        job = bg.ShellJob(argv, folder, label=label, env=env, owner=owner,
                          run_label=run_label)
        job.principal = principal
        return job

    job = bg.get_registry().submit(_make, kind="shell", owner=owner)
    _ports.watch(job)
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


def end_principal(key_hash: Optional[str]) -> list[tuple[str, str]]:
    """A key was revoked: stop every running job that key started, kept ones
    too (with None: every job any keystore key started)."""
    reg = bg.get_registry()
    out: list[tuple[str, str]] = []
    for job_id in reg.ids(kind="shell"):
        job = reg.get(job_id)
        if (job is None or job.state != "running" or job.principal is None
                or (key_hash is not None and job.principal != key_hash)):
            continue
        try:
            out.append((job.id, stop(job)))
        except Exception as e:        # noqa: BLE001 - returned as the outcome
            out.append((job.id, f"kill FAILED - {type(e).__name__}: {e}"))
    return out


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
            release(owner, principal=principal)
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
