# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder CLI's client of a localm server's background jobs
(``/api/coder/jobs``, served by ``plugins/builtin/coder/plug.py`` on
:mod:`.jobctl`).

A CLI run attached to a localm server on this machine starts its background
shell jobs through :class:`RemoteJobs`, so the server holds them: they share one
list, one cap and one stop path with the GUI's jobs, and a job the user keeps
runs on after the CLI exits, until the server stops. While the run has jobs
there, it holds a lease (``GET /api/coder/jobs/lease``); the server releases
the run's jobs that are not kept when the run ends (``POST
/api/coder/jobs/release``) or :data:`~.jobctl.LEASE_GRACE_S` seconds after the
lease dropped and was not opened again.

:func:`for_backend` gives the host of a backend: a :class:`RemoteJobs` for a
localm server on a loopback address, else None (the run keeps its jobs itself,
:data:`~.jobctl.local_jobs`).
"""

from __future__ import annotations

import threading
from typing import Optional
from urllib.parse import quote, urlsplit

_TIMEOUT_S = 15.0
_STOP_TIMEOUT_S = 130.0
_OUTPUT_CHARS = 32_000
_LEASE_READ_TIMEOUT_S = 45.0
_LEASE_RETRY_S = 2.0
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class JobsUnavailable(Exception):
    """The server did not take a jobs request: it is not answering, it has no
    jobs routes (an older localm), or it refused the caller. *reason* says
    which, in words for the user and the model."""

    def __init__(self, reason: str, *, route_missing: bool = False,
                 refused: bool = False, uncertain: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.route_missing = route_missing
        self.refused = refused
        # The request reached the server but no answer came back in time, so
        # what it did is not known.
        self.uncertain = uncertain


class RemoteJob:
    """A snapshot of one job the server holds, read from its record."""

    kind = "shell"

    def __init__(self, record: dict, host: RemoteJobs) -> None:
        self._rec = dict(record)
        self._host = host
        self.id = str(record.get("id", ""))
        self.label = str(record.get("label") or "")
        self.state = str(record.get("state") or "running")
        self.pid = record.get("pid")
        self.owner = record.get("owner")
        self.disposition = str(record.get("disposition") or "with_run")
        self.ports = [dict(p) for p in record.get("ports") or [] if isinstance(p, dict)]

    def status(self) -> dict:
        rec = self._rec
        return {
            "id": self.id, "kind": "shell", "label": self.label, "state": self.state,
            "pid": self.pid, "started_at": rec.get("started_at") or 0.0,
            "finished_at": rec.get("finished_at"),
            "elapsed": float(rec.get("elapsed") or 0.0),
            "result": rec.get("result"), "error": rec.get("error"),
            "warnings": list(rec.get("warnings") or []),
            "disposition": self.disposition, "run_label": rec.get("run_label"),
            "left": rec.get("left"),
            "ports": [dict(p) for p in self.ports],
        }

    def output(self) -> tuple[str, str, int]:
        rec = self._rec
        return (str(rec.get("stdout") or ""), str(rec.get("stderr") or ""),
                int(rec.get("dropped_chars") or 0))

    def kill(self) -> str:
        return self._host.stop(self)


class _Lease:
    """One open lease stream for *owner*, reopened while it is wanted."""

    def __init__(self, host: RemoteJobs, owner: str) -> None:
        self._host = host
        self._owner = owner
        self._closed = threading.Event()
        self._resp = None
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="coder-job-lease",
                                       daemon=True)
        self.thread.start()

    def _run(self) -> None:
        import requests

        from localm.loopback_http import direct
        warned = False
        while not self._closed.is_set():
            try:
                resp = requests.get(
                    self._host.url("/api/coder/jobs/lease"),
                    params={"owner": self._owner}, headers=self._host.headers(),
                    stream=True, verify=self._host.verify, allow_redirects=False,
                    timeout=(5.0, _LEASE_READ_TIMEOUT_S), **direct(self._host.url("")))
                with self._lock:
                    self._resp = resp
                if resp.status_code == 404:
                    from localm.debuglog import logger
                    logger.debug("coder: the server has no lease route for "
                                 "background jobs (HTTP 404); the job start says "
                                 "where the jobs run instead")   # The start's own refusal is the warning the user sees.
                    return
                if resp.status_code in (401, 403):
                    from localm.debuglog import logger
                    logger.warning("coder: the server refused the lease on the "
                                   "background jobs of this run (HTTP %d); it stops "
                                   "the jobs that are not kept %gs after this run's "
                                   "last lease", resp.status_code, _lease_grace())
                    return
                if resp.status_code != 200:
                    raise OSError(f"HTTP {resp.status_code}")
                warned = False
                for _line in resp.iter_lines():
                    if self._closed.is_set():
                        break
            except Exception as e:                          # noqa: BLE001
                if not self._closed.is_set() and not warned:
                    warned = True
                    from localm.debuglog import logger
                    logger.warning("coder: the lease on the background jobs of "
                                   "this run dropped (%s); reconnecting. After %gs "
                                   "without it the server stops the jobs that are "
                                   "not kept.", e, _lease_grace())
            finally:
                with self._lock:
                    resp, self._resp = self._resp, None
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:                       # noqa: BLE001
                        pass
            self._closed.wait(_LEASE_RETRY_S)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            resp = self._resp
        if resp is not None:
            try:
                resp.close()
            except Exception:                               # noqa: BLE001
                pass


def _lease_grace() -> float:
    from .jobctl import LEASE_GRACE_S
    return LEASE_GRACE_S


class RemoteJobs:
    """The jobs of a CLI run held by the localm server at *root* (its address
    without ``/v1``), reached with *token*. Same methods as
    :class:`~.jobctl.LocalJobs`. Every method raises :class:`JobsUnavailable`
    when the server does not answer or refuses."""

    remote = True

    def __init__(self, root: str, token: Optional[str], *, verify: bool | str = True,
                 keeps: bool = True, why: Optional[str] = None) -> None:
        self.root = root.rstrip("/")
        self.token = token
        self.verify = verify
        self.where = f"the localm server at {self.root}"
        # Whether a job on this server can outlive the run: False for a server
        # the run started itself and stops when it ends (localm coder --new);
        # *why* says so.
        self.keeps = keeps
        self.why = why
        self.noted = False
        # Why starts go to this process instead, once the server has said it
        # cannot take them (no jobs routes, or a refusal); None while it can.
        self.unusable: Optional[str] = None
        self._leases: dict[str, _Lease] = {}
        self._lock = threading.Lock()

    def url(self, path: str) -> str:
        return self.root + path

    def headers(self) -> dict:
        headers = {"X-Client-Id": "coder"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _call(self, method: str, path: str, *, timeout: Optional[float] = None, **kw):
        import requests

        from localm.loopback_http import direct
        timeout = _TIMEOUT_S if timeout is None else timeout
        try:
            resp = requests.request(method, self.url(path), headers=self.headers(),
                                    verify=self.verify, timeout=timeout,
                                    allow_redirects=False, **direct(self.url("")), **kw)
        except requests.ReadTimeout as e:
            raise JobsUnavailable(
                f"{self.where} did not answer within {timeout:g}s",
                uncertain=True) from e
        except requests.RequestException as e:
            raise JobsUnavailable(
                f"{self.where} is not answering ({type(e).__name__})") from e
        if 300 <= resp.status_code < 400:
            from localm.credential_redirects import never_follows_message
            loc = resp.headers.get("Location", "?")
            resp.close()
            raise JobsUnavailable(f"{self.where} answered HTTP {resp.status_code}: "
                                  + never_follows_message(loc))
        return resp

    def _json(self, resp) -> dict:
        try:
            data = resp.json()
        except (ValueError, RecursionError) as e:
            raise JobsUnavailable(f"{self.where} answered something that is not "
                                  "a job record", uncertain=True) from e
        if not isinstance(data, dict):
            raise JobsUnavailable(f"{self.where} answered something that is not "
                                  "a job record", uncertain=True)
        return data

    def _record(self, resp) -> dict:
        """The job record *resp* carries; one without an id is no record."""
        rec = self._json(resp)
        if not isinstance(rec.get("id"), str) or not rec.get("id"):
            raise JobsUnavailable(f"{self.where} answered something that is not "
                                  "a job record", uncertain=True)
        return rec

    @staticmethod
    def _detail(resp) -> str:
        try:
            data = resp.json()
        except (ValueError, RecursionError):
            return (resp.text or "").strip()[:300]
        if isinstance(data, dict) and data.get("detail") is not None:
            return str(data["detail"])[:300]
        return str(data)[:300]

    def _refusal(self, resp) -> JobsUnavailable:
        code = resp.status_code
        if code in (401, 403):
            return JobsUnavailable(
                f"{self.where} refused this run's key for background jobs "
                f"(HTTP {code}: {self._detail(resp)})", refused=True)
        return JobsUnavailable(f"{self.where} answered HTTP {code}: "
                               f"{self._detail(resp)}")

    def start(self, argv, cwd, *, label: str, env: Optional[dict],
              owner: Optional[str], disposition: str = "with_run"):
        """``(job, how)`` like :func:`~.jobctl.launch`. Raises
        :class:`~.background.JobCapacityError` at a cap, OSError when the server
        could not start the command, and :class:`JobsUnavailable`."""
        from localm.config import coder_command_mark
        from .background import JobCapacityError
        body = {"argv": argv, "cwd": str(cwd), "env": env, "owner": owner,
                "label": label, "disposition": disposition,
                "approved": not coder_command_mark()}
        # The lease opens before the request, so a job the server started is
        # covered even when its answer is lost. A start that surely started
        # nothing closes a lease it opened.
        opened = bool(owner) and not self.holds(owner)
        if owner:
            self.hold(owner)
        try:
            resp = self._call("POST", "/api/coder/jobs", json=body)
            if resp.status_code == 404:
                raise JobsUnavailable(
                    f"{self.where} has no background jobs routes (an older localm)",
                    route_missing=True)
            if resp.status_code == 409:
                raise JobCapacityError(self._detail(resp))
            if resp.status_code == 400:
                detail = self._detail(resp)
                if detail.startswith("cwd must be"):
                    raise JobsUnavailable(
                        f"{self.where} cannot run a job in this folder ({detail})")
                raise OSError(detail)
            if resp.status_code != 200:
                raise self._refusal(resp)
            rec = self._record(resp)
        except JobsUnavailable as e:
            if opened and not e.uncertain:
                self.drop(owner)
            raise
        except Exception:
            if opened:
                self.drop(owner)
            raise
        how = {"duplicate": bool(rec.get("duplicate")),
               "inherited_keep": bool(rec.get("inherited_keep"))}
        return RemoteJob(rec, self), how

    def get(self, job_id: str, *, sample_ports: bool = False,
            output_chars: int = _OUTPUT_CHARS) -> Optional[RemoteJob]:
        """The job *job_id*, its ports sampled now by the server, with the last
        *output_chars* characters of its output, or None when the server has no
        such job."""
        resp = self._call("GET", f"/api/coder/jobs/{quote(str(job_id), safe='')}",
                          params={"output_chars": output_chars})
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise self._refusal(resp)
        return RemoteJob(self._record(resp), self)

    def list(self, owner) -> list[dict]:
        params = {"owner": owner} if owner else {}
        resp = self._call("GET", "/api/coder/jobs", params=params)
        if resp.status_code != 200:
            raise self._refusal(resp)
        jobs = self._json(resp).get("jobs")
        return [j for j in jobs if isinstance(j, dict)] if isinstance(jobs, list) else []

    def ids(self, owner=None) -> list:
        return [j.get("id") for j in self.list(owner)]

    def clear(self) -> list[str]:
        """Take the jobs that have ended out of the server's list. Returns the
        ids taken out."""
        resp = self._call("DELETE", "/api/coder/jobs")
        if resp.status_code != 200:
            raise self._refusal(resp)
        cleared = self._json(resp).get("cleared")
        return [str(i) for i in cleared] if isinstance(cleared, list) else []

    def set_disposition(self, job_id: str, disposition: str) -> None:
        resp = self._call("POST", f"/api/coder/jobs/{quote(str(job_id), safe='')}/disposition",
                          json={"disposition": disposition})
        if resp.status_code == 404:
            raise KeyError(job_id)
        if resp.status_code != 200:
            raise self._refusal(resp)

    def stop(self, job) -> str:
        resp = self._call("POST", f"/api/coder/jobs/{quote(str(job.id), safe='')}/stop",
                          timeout=_STOP_TIMEOUT_S)
        if resp.status_code == 404:
            return "already gone: the server no longer has this job"
        if resp.status_code != 200:
            raise self._refusal(resp)
        return str(self._json(resp).get("outcome") or "")

    def release(self, owner, *, keep_lease: bool = False) -> list[tuple[str, str]]:
        """Stop the jobs of the run *owner* on the server that are not kept.
        The lease of *owner* is closed after the release (the run ended),
        unless *keep_lease* (the run goes on, as after Ctrl+C in the REPL)."""
        try:
            resp = self._call("POST", "/api/coder/jobs/release", json={"owner": owner},
                              timeout=_STOP_TIMEOUT_S)
            if resp.status_code != 200:
                raise self._refusal(resp)
            stopped = self._json(resp).get("stopped") or []
            return [(str(s.get("id")), str(s.get("outcome"))) for s in stopped
                    if isinstance(s, dict)]
        finally:
            if not keep_lease:
                self.drop(owner)

    def holds(self, owner) -> bool:
        """Whether the run *owner* has started a job here and not ended."""
        with self._lock:
            return owner in self._leases

    def hold(self, owner: str) -> None:
        """Open the lease of *owner* unless it is open."""
        with self._lock:
            if owner not in self._leases:
                self._leases[owner] = _Lease(self, owner)

    def drop(self, owner) -> None:
        with self._lock:
            lease = self._leases.pop(owner, None)
        if lease is not None:
            lease.close()

    def close(self) -> None:
        """Close every lease. The server then stops the jobs that are not kept
        after its grace."""
        with self._lock:
            leases, self._leases = list(self._leases.values()), {}
        for lease in leases:
            lease.close()


def for_backend(backend) -> Optional[RemoteJobs]:
    """A :class:`RemoteJobs` for *backend* when it talks to a localm server
    on a loopback address (``HTTPBackend`` built with ``localm_server=True``),
    else None."""
    if not getattr(backend, "_local_server", False) or getattr(backend, "anthropic", False):
        return None
    base = str(getattr(backend, "_base_url", "") or "")
    try:
        host = (urlsplit(base).hostname or "").lower()
    except ValueError:
        return None
    if host not in _LOOPBACK_HOSTS and not host.startswith("127."):
        return None
    root = base[:-3] if base.endswith("/v1") else base
    return RemoteJobs(root, getattr(backend, "_api_key", None) or None,
                      verify=getattr(backend, "_verify", True))
