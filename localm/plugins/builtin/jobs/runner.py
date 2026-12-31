# SPDX-License-Identifier: AGPL-3.0-or-later
"""Execute a single job and return a result record.

``run_job(job, *, engine=None)`` runs the job's prompt and returns a dict:
    {status: "ok"|"error"|"skipped"|"stopped"|"tests fail", output: str, error: str|None,
     started: float, finished: float}
("skipped": the run had nothing to do, e.g. a memory job in privacy mode.
"stopped": the user stopped it; output is what it had written so far.
"tests fail": a coder run did its work and tests fail; output is its answer.)

It NEVER raises - any failure is caught and reported as an ``error`` result, so
a scheduler tick can safely run many jobs in a row.

task_kind "chat":  the prompt is run against the inference engine. A passed-in
    ``engine`` is reused; a running server routes it through its own engine or
    an accepted peer (``_served_engine``); headless, one is loaded via the
    model manager from the job's ``model`` (or the routed/active/first
    registered model, ``_headless_routed_model``).
task_kind "coder": a coder Agent runs the prompt in the job's ``cwd`` with the
    job's ``scope`` and the current privacy mode. The coder path is best-effort:
    a full agentic run needs the coder extra installed and a working backend.
task_kind "rag":   the job's ``collection`` is re-synced against the folders it
    was indexed from (``Collection.resync``), picking up files added or changed
    since and flagging ones that vanished. Loads no chat model.

Results are explicit user data (the store saves them in every privacy mode), but
any session TRACE a run would leave (audit JSONL, transcripts) still honours
``effective_unattended_mode`` - the coder Agent is constructed with the resolved mode, and
the chat path writes no trace of its own.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from localm import debuglog
from localm.debuglog import logger
from localm.plugins.builtin.jobs.store import (TASK_KIND_SCOPES, Job, JobStore,
                                              RunStopped)

# Upper bound on how long the runner blocks its worker thread waiting for the server
# loop to complete a guarded shared-engine unload. Must stay above unload_one_model's
# own vram.wait_for_vram_release window, so reaching this bound means the server loop
# is wedged rather than an unload merely running long. On timeout the caller degrades
# to loading alongside rather than hanging.
_EVICT_TIMEOUT_S = 60.0

# Shared between the log line and the job's own output note below. Hedged, because
# this re-check cannot tell a revoked or expired key apart from an owner key that was
# rolled since the job was created.
_SHELL_DOWNGRADE_REASON = (
    "its authorization could not be re-confirmed at run time (the owning key "
    "may have been revoked or expired, or - if it was originally the owner "
    "key - simply rolled since this job was created)")


_NO_MODEL = ("No model to run this job. Add one on the Models page, or with "
             "'localm pull'.")


_NOT_STARTED = ("This job was not started, and nothing was changed: its task needs to run a program, but the job "
                "may not run any. Change the task, or have the coder set the job up again with the right to run programs.")


class _Skipped(Exception):
    """A run that deliberately did nothing; its message is the run's output."""


class _TestsFail(Exception):
    """A coder run that ended with failing tests; its message is the run's output."""


class _Explained:
    """Marks a failure whose message is the whole sentence a person reads."""


class JobError(_Explained, RuntimeError):
    """A run that failed for a reason localm names."""


class JobRefused(_Explained, PermissionError):
    """A run localm refused or ended for lack of rights."""


class _LiveRun:
    """A run in progress. ``stop`` asks it to end. When the key that created
    the job can be revoked (*revocable*) and stops being valid, ``revoked`` is
    set. Either one also cancels its coder agent, if any."""

    def __init__(self, job: Job, revocable: bool = True) -> None:
        self.job = job
        self.revocable = revocable
        # auth.cuts_at_start of the creating key.
        self.key_cuts: Optional[int] = None
        if revocable:
            from localm.auth import cuts_at_start
            self.key_cuts = cuts_at_start(job.owner)
        self.revoked: Optional[str] = None
        self.stop_event = threading.Event()
        self.started = time.time()
        self.agent: Optional[Any] = None

    @property
    def stopped(self) -> bool:
        return self.stop_event.is_set()

    def stop(self) -> None:
        if not self.stopped:
            logger.info("jobs: job %s is being stopped by the user", self.job.id)
            self.stop_event.set()
        cancel = getattr(self.agent, "cancel", None)
        if callable(cancel):
            cancel("the run was stopped")

    def raise_if_ended(self) -> None:
        """Raise PermissionError when the run was revoked, else RunStopped
        when it was stopped."""
        if self.revoked is not None:
            raise JobRefused(f"{self.revoked}, so it was stopped")
        if self.stopped:
            raise RunStopped()

    def revoke(self, why: str) -> None:
        if self.revoked is None:
            self.revoked = why
            logger.warning("jobs: job %s is being stopped: %s", self.job.id, why)
        cancel = getattr(self.agent, "cancel", None)
        if callable(cancel):
            cancel(why)


# Runs in progress, keyed by thread id. The revoke listener, the key watch and
# stop_run read it; run_job adds and removes its own entry.
_LIVE_RUNS: dict[int, _LiveRun] = {}
_LIVE_RUNS_LOCK = threading.Lock()
_KEY_WATCH_INTERVAL_S = 5.0
_key_watch_running = False

_REVOKED_DURING_RUN = ("The key that created this job was revoked, expired or lost "
                       "a right while the job ran")


def _revoke_live_runs(key_hash: Optional[str]) -> None:
    """Revoke listener (``auth.add_revoke_listener``): stop every live run whose
    job was created by the keystore key with sha256 *key_hash*, or by any keystore
    key when *key_hash* is None."""
    with _LIVE_RUNS_LOCK:
        runs = [r for r in _LIVE_RUNS.values()
                if r.revocable and (key_hash is None or r.job.owner == key_hash)]
    for r in runs:
        r.revoke(_REVOKED_DURING_RUN)


def _watch_live_run_keys() -> None:
    """Every ``_KEY_WATCH_INTERVAL_S`` seconds, re-check the creating key of each
    live run (``auth.key_hash_live_checked``, ``_creator_refusal``), so a
    revoke by another process, an expiry or a lost right also stops the run. A tick on which the keystore cannot be
    read stops nothing and logs a warning. Exits when no live run is left."""
    global _key_watch_running
    from localm import auth
    while True:
        time.sleep(_KEY_WATCH_INTERVAL_S)
        with _LIVE_RUNS_LOCK:
            runs = [r for r in _LIVE_RUNS.values() if r.revocable]
            if not runs:
                _key_watch_running = False
                return
        for r in runs:
            try:
                if r.revoked is not None:
                    continue
                live = auth.key_hash_live_checked(r.job.owner, r.key_cuts)
                if live is None:
                    logger.warning("jobs: could not read the keystore to re-check the "
                                   "key of running job %s; it keeps running until "
                                   "the next check", r.job.id)
                    continue
                if not live or _creator_refusal(r.job):
                    r.revoke(_REVOKED_DURING_RUN)
            except Exception as e:
                logger.warning("jobs: the key re-check of running job %s failed: %s",
                               r.job.id, e)


def _register_live_run(job: Job) -> Optional[_LiveRun]:
    """Track *job*'s run so that it can be stopped, and, when a revocable key
    created it, revoked."""
    global _key_watch_running
    run = _LiveRun(job, revocable=not _created_by_owner(job))
    start = False
    with _LIVE_RUNS_LOCK:
        _LIVE_RUNS[threading.get_ident()] = run
        if run.revocable and not _key_watch_running:
            _key_watch_running = start = True
    if start:
        try:
            threading.Thread(target=_watch_live_run_keys, name="jobs-key-watch",
                             daemon=True).start()
        except RuntimeError as e:
            with _LIVE_RUNS_LOCK:
                _key_watch_running = False
            logger.warning("jobs: the key watch for running jobs could not start (%s); "
                           "only a revoke in this process stops a running job", e)
    return run


def stop_run(job_id: str) -> bool:
    """Ask the run of job *job_id* in this process to stop. False when this
    process is not running it. Also stamps the job's ``last_run``, so an
    interval job is not due again at once."""
    with _LIVE_RUNS_LOCK:
        runs = [r for r in _LIVE_RUNS.values() if r.job.id == job_id]
    if not runs:
        return False
    for run in runs:
        run.stop()
    try:
        JobStore().update(job_id, last_run=time.time())
    except Exception as e:
        logger.warning("jobs: could not note the stop of job %s in the job store "
                       "(%s); its result still records it when the run ends",
                       job_id, e)
    return True


def running_runs() -> dict:
    """``{job_id: {"started": epoch seconds, "stopping": bool}}`` of the runs
    in this process."""
    with _LIVE_RUNS_LOCK:
        return {r.job.id: {"started": r.started, "stopping": r.stopped}
                for r in _LIVE_RUNS.values()}


# Called with (job, stop) when a run starts; returns a function called with the
# run's status when it ends. Set by the server that lists running operations.
_run_tracker = None


def set_run_tracker(tracker) -> None:
    global _run_tracker
    _run_tracker = tracker


def _track(job: Job, live: _LiveRun):
    if _run_tracker is None:
        return None
    try:
        return _run_tracker(job, live.stop)
    except Exception as e:
        logger.warning("jobs: the run of job %s is not listed as an operation: %s",
                       job.id, e)
        return None


def _raise_if_revoked() -> None:
    """``raise_if_ended`` of the run on this thread, if any."""
    live = _current_live_run()
    if live is not None:
        live.raise_if_ended()


def _current_live_run() -> Optional[_LiveRun]:
    with _LIVE_RUNS_LOCK:
        return _LIVE_RUNS.get(threading.get_ident())


def _install_revoke_listener() -> None:
    from localm import auth
    auth.add_revoke_listener(_revoke_live_runs)


_install_revoke_listener()


def _skip_memory_before_loading() -> None:
    """Raise _Skipped when a memory job has nothing to do (privacy mode), so no
    model is served or loaded for it. A memory plugin that cannot be reached is
    left to _run_memory, which reports it."""
    from localm.plugins.lookup import plugin_api
    try:
        memory = plugin_api("memory", "plug")
        reason = memory.synthesis_skip_reason()
    except Exception as e:
        logger.debug("jobs: memory pre-check skipped: %s", e)
        return
    if reason:
        raise _Skipped(memory.skipped_because(reason))


def _log_failure(job: Job, err: BaseException) -> None:
    """Log a failed run: a line naming the job and the exception's type, and its
    text as debug-log content, or a note that the text was withheld. A warning,
    or for a failure localm explains (its result already says it), info."""
    level = logging.INFO if isinstance(err, _Explained) else logging.WARNING
    line, args = "jobs: job %s (%s) failed: %s", [job.id, job.task_kind, type(err).__name__]
    if not debuglog.log_content("jobs: job %s failure cause: %s: %s", job.id,
                                type(err).__name__, err, level=level):
        line += " (%s)"
        args.append("cause withheld in privacy mode" if debuglog.debug_enabled()
                    else "cause withheld without a debug log")
    logger.log(level, line, *args)


def run_job(job: Job, *, engine=None) -> dict:
    """Run *job* and return a result record. Dispatches on task_kind and never
    raises.

    When no *engine* is passed for a chat/memory job, the runner loads one itself
    and UNLOADS it again afterwards, so a sequence of headless runs does not stack
    model loads in VRAM. A shared engine is NEVER unloaded here - neither one passed
    in by the live server, nor the live server's shared engine that _load_engine may
    REUSE even for an engine=None call; only a genuinely fresh, runner-loaded engine
    is freed in the finally."""
    started = time.time()
    owned_engine = None
    routing_notes: list[str] = []
    search_notes: list[dict] = []
    repeats: list[str] = []
    live = None
    finished = None
    status = "error"

    def _record(status_: str, output: str, error: Optional[str]) -> dict:
        nonlocal status
        status = status_
        return {
            "status": status_,
            "output": output,
            "error": error,
            "prompt": job.prompt,
            "task_kind": job.task_kind,
            "model": job.model,
            "started": started,
            "finished": time.time(),
        }

    try:
        refusal = _creator_refusal(job)
        if refusal:
            logger.warning("jobs: job %s was not run: %s", job.id, refusal)
            raise JobRefused(refusal)
        live = _register_live_run(job)
        if live is not None:
            finished = _track(job, live)
        eng = engine
        if job.task_kind == "memory":
            _skip_memory_before_loading()
        if job.task_kind in ("chat", "memory"):
            served = _served_engine(job, engine, notes=routing_notes)
            if served is not None:
                eng = served
        if job.task_kind in ("chat", "memory") and eng is None:
            # _load_engine reports whether it REUSED the live server's shared engine
            # (http_server._engine) or loaded a FRESH one. Only a fresh engine is
            # owned (and unloaded in the finally); a reused shared engine belongs to
            # the host. The verdict is taken from _load_engine rather than re-read
            # from _engine.
            eng, reused = _load_engine(_headless_routed_model(job, notes=routing_notes))   # may raise (model not found) -> caught below
            if eng is not None and not reused:
                owned_engine = eng          # we loaded it, so we unload it after the run
        # A stop that arrived while the model loaded ends the run here.
        _raise_if_revoked()
        if job.task_kind == "chat":
            output = _run_chat(job, engine=eng, search_notes=search_notes, repeats=repeats)
        elif job.task_kind == "coder":
            output = _run_coder(job, engine=engine)
        elif job.task_kind == "memory":
            output = _run_memory(job, engine=eng)
        elif job.task_kind == "rag":
            output = _run_rag(job)
        else:
            raise ValueError(f"unknown task_kind: {job.task_kind!r}")
        if live is not None and live.revoked is not None:
            raise JobRefused(f"{live.revoked}, so its output was discarded")
        if live is not None and live.stopped:
            raise RunStopped(output)
        record = _record("ok", output, None)
        if job.task_kind in ("chat", "memory") and eng is not None:
            record["answered_by"] = getattr(eng, "display_name", None)
        if routing_notes:
            record["routing"] = "; ".join(routing_notes)
        if search_notes:
            record["web_search"] = " ".join(n["text"] for n in search_notes)
            record["web_notices"] = search_notes
        if repeats:
            record["repeated"] = repeats[-1]
        if job.task_kind == "chat":
            from localm.plugins.builtin.jobs.webtool import web_enabled
            if web_enabled() and not _may_use_web(job):
                record["no_web"] = True
        return record
    except _Skipped as e:
        return _record("skipped", str(e), None)
    except _TestsFail as e:
        return _record("tests fail", str(e), None)
    except (Exception, KeyboardInterrupt) as e:
        if live is not None and live.revoked is not None:
            if not isinstance(e, PermissionError):
                # The type only: the text can hold the run's discarded output.
                logger.warning("jobs: job %s ended on %s after its key was revoked",
                               job.id, type(e).__name__)
                e = JobRefused(f"{live.revoked}, so it was stopped")
        elif (isinstance(e, (RunStopped, KeyboardInterrupt))
                or (live is not None and live.stopped)):
            return _record("stopped", getattr(e, "text", ""), None)
        _log_failure(job, e)
        if isinstance(e, _Explained):
            return _record("error", "", str(e))
        text = f"{type(e).__name__}: {e}"
        if not _created_by_owner(job):
            from localm.rag._store.shown import told_a_key
            text = told_a_key(text, {})
        return _record("error", "", text)
    finally:
        if live is not None:
            with _LIVE_RUNS_LOCK:
                if _LIVE_RUNS.get(threading.get_ident()) is live:
                    del _LIVE_RUNS[threading.get_ident()]
        if owned_engine is not None:
            _unload_engine(owned_engine)
        if finished is not None:
            try:
                finished(status)
            except Exception as e:
                logger.warning("jobs: the operation entry of job %s was not ended: %s",
                               job.id, e)


def _evict_shared_engine_for_media(live) -> str:
    """Free the shared live-server chat engine to make VRAM room for this job's
    model, through the SAME guarded path the server's own unload uses.

    The engine belongs to the running server, so a raw ``live.unload()`` on this
    worker thread is unsafe two ways:
      * it ignores the in-flight-request PIN (``active_requests``): a chat may be
        generating on it right now, and unloading frees VRAM out from under that
        request while racing the native free; and
      * it runs OFF the event loop, so a concurrent request's ``get_engine()`` fast
        path can hand the being-freed engine back and pin it (the gguf backend
        clears ``.loaded`` only AFTER ``_llm.close()``, so the engine still reads
        loaded mid-free).
    ``unload_one_model`` closes both: without force it never cancels or unloads a
    pinned engine (``active_requests`` > 0 after its wait -> ``"confirm_required"``)
    and, run ON the loop, serializes with ``get_engine`` and
    the synchronous ``_pin``. So it is submitted to the server loop via
    ``run_coroutine_threadsafe`` and this thread blocks on the result. It also does
    its own VRAM-release wait on the loop, so no separate wait here.

    Returns the unload status (``"unloaded"`` / ``"confirm_required"`` /
    ``"already_unloaded"``),
    or ``"skipped"`` when the server loop is unreachable - in which case the shared
    engine is NOT raw-unloaded and is left resident: the job model loads alongside
    it. Every degrade is logged, not silent."""
    from localm.debuglog import logger as _dbg
    from localm.inference import http_server as _hs

    loop = getattr(_hs, "_server_loop", None)
    name = getattr(live, "display_name", None)
    if loop is None or not loop.is_running() or not name:
        _dbg.debug("jobs: cannot reach the server loop to evict the shared chat "
                   "engine safely; leaving it resident and loading the job model "
                   "alongside it (may be tight on VRAM)")
        return "skipped"
    try:
        fut = asyncio.run_coroutine_threadsafe(_hs.unload_one_model(name), loop)
        res = fut.result(timeout=_EVICT_TIMEOUT_S)
    except Exception as e:
        # The guarded unload could not complete (loop wedged, unload raised, or the
        # wait timed out). No raw-unload fallback: report, and let the caller load
        # alongside the still-resident engine.
        _dbg.debug("jobs: guarded shared-engine unload did not complete (%s); "
                   "loading the job model without evicting the live engine", e)
        return "error"
    status = res.get("status", "unloaded") if isinstance(res, dict) else "unloaded"
    if status in ("in_use", "confirm_required"):
        _dbg.debug("jobs: the shared chat engine is serving a request (pinned), so "
                   "it was not evicted for this job; loading the job model alongside it")
    return status


def _unload_engine(eng) -> None:
    """Release a model the runner loaded itself, freeing VRAM for the next run.
    Best-effort, but a failure is surfaced (not silenced): a leaked model would
    accumulate across scheduled runs while the job still reported success."""
    unload = getattr(eng, "unload", None)
    if not callable(unload):
        return
    try:
        unload()
    except Exception as e:
        logger.warning("jobs: failed to unload the run's own engine: %s", e)


# --------------------------------------------------------------------------- #
#  chat                                                                        #
# --------------------------------------------------------------------------- #

def _may_use_web(job: Job) -> bool:
    """Whether *job* may search the web and read pages: a job of the owner, or one
    whose key holds the ``web`` scope now."""
    if _created_by_owner(job):
        return True
    from localm import scopes as S
    from localm.auth import scopes_for_key_hash
    return S.grants(scopes_for_key_hash(job.owner) or set(), S.WEB)


def _uses_web(job: Job) -> bool:
    """Whether a run of the chat job *job* gets the web tool."""
    from localm.plugins.builtin.jobs.webtool import web_enabled
    return web_enabled() and _may_use_web(job)


def _run_chat(job: Job, *, engine=None, search_notes: Optional[list] = None,
              repeats: Optional[list] = None) -> str:
    """Run the prompt through the inference engine and return the reply text.

    Scheduled chat jobs get the same web-search tool the interactive chat has; the
    bounded tool loop and the net_mode gating live in :mod:`webtool`. The chat path
    leaves no session trace of its own (no audit or transcript writes here), so it
    is privacy-safe regardless of mode; the explicit result is saved by the store
    like any other generated artifact. *search_notes* receives who answered the
    run's web searches, *repeats* what came of a reply that only repeated itself."""
    eng = engine
    if eng is None:
        raise JobError(_NO_MODEL)
    from localm.plugins.builtin.jobs import webtool
    # Pin for the WHOLE tool-calling loop (run_chat_with_web can drive several
    # rounds), not per-round.
    from localm.inference.http_server import driving_engine
    live = _current_live_run()
    with driving_engine(eng):
        return webtool.run_chat_with_web(
            eng, job.prompt, check=_raise_if_revoked, notes=search_notes, allowed=_may_use_web(job),
            repeats=repeats,
            stop_requested=None if live is None else live.stop_event.is_set)


# Longest a job waits for the server to load the model it runs on.
_SERVED_LOAD_TIMEOUT_S = 1800.0


def _routing_note(decision) -> Optional[str]:
    """One line naming the model capability routing suggested and did not load
    for a job, with the reason; None when it suggested none."""
    if not decision.suggested or decision.routed:
        return None
    gaps = ", ".join(sorted(decision.gaps)) or "this job"
    why = f": {decision.ask_reason}" if decision.ask_reason else ""
    return (f"{decision.suggested} could answer this job ({decision.current} lacks "
            f"{gaps}); it was not loaded{why}")


def _served_engine(job: Job, live, *, notes: Optional[list] = None):
    """The running server's engine a chat or memory job runs on, or None when
    this process runs no server (a headless ``localm job run``). A routing
    suggestion that was not loaded, or a routed load refused at load time, is
    appended to *notes* as one line with its reason.

    A job's own ``model`` is always the one used. Without one, the server's
    loaded model (*live*) runs it, unless a chat job needs structured tool calls
    (web access on) or a longer window than that model was trained for, and an
    installed model has them: then that one does. When the resolved model has
    an accepted peer route, that peer answers it and nothing is loaded here.
    Otherwise the load goes through the server's own model management
    (``get_engine``) without changing the model other requests use."""
    import asyncio
    from localm.inference import http_server as hs
    loop = hs._server_loop
    if loop is None or not loop.is_running():
        return None
    if job.model:
        from localm.model_manager import unregistered_model_error
        bad = unregistered_model_error(job.model)
        if bad:
            raise JobError(bad)
    required = []
    if job.task_kind == "chat" and _uses_web(job):
        required.append("tool_use")
    messages = [{"role": "user", "content": job.prompt or ""}]
    decision = hs.plan_capability_route(job.model or None, messages, required,
                                        pin_model=bool(job.model))
    target = decision.resolved
    note = _routing_note(decision)
    if note:
        logger.info("jobs: %s", note)
        if notes is not None:
            notes.append(note)
    if not target:
        return live

    from localm import peer_routing
    peer = peer_routing.get_route(target)
    if peer is not None:
        return _peer_served_engine(peer)

    if (live is not None and getattr(live, "loaded", False)
            and getattr(live, "display_name", None) == target):
        return live
    names = [target] + [n for n in (decision.candidates or ()) if n != target]
    if decision.routed and decision.current:
        names.append(decision.current)
    last_error = None
    for name in names:
        fut = asyncio.run_coroutine_threadsafe(
            hs.get_engine(name, activate=False,
                          skip_if_latched=decision.routed and name != decision.current,
                          routed=decision.routed and name != decision.current),
            loop)
        try:
            return fut.result(timeout=_SERVED_LOAD_TIMEOUT_S)
        except hs.RouteRefused as e:
            refused = f"{name} was not loaded: {e.reason}"
            logger.info("jobs: %s", refused)
            if notes is not None:
                notes.append(refused)
            last_error = JobError(refused)
            continue
        except Exception as e:
            detail = getattr(e, "detail", None) or str(e)
            last_error = JobError(f"Could not load {name}: {detail}")
            if job.model:
                raise last_error from e
            logger.warning("jobs: %s", last_error)
    if live is not None:
        return live
    raise last_error or JobError(
        "No model could be loaded for this job. Check the model on the Models page.")


def _peer_served_engine(route):
    """An engine that answers *route*'s model through its peer, loading
    nothing here. Raises RuntimeError, sending nothing, when the peer does not
    confirm it records the job's chat no more than this instance's chat mode
    allows (``peer_routing.chat_route_mode``)."""
    from localm import peer_routing
    from localm.inference.http_engine import HttpEngine
    mode = peer_routing.chat_route_mode()
    try:
        peer_routing.ensure_peer_keeps_mode(route.safe_dict(), route.api_key, mode)
    except peer_routing.PeerUnreachable as e:
        raise JobError(
            f"'{route.model}' is routed to the localm instance at {route.host}:"
            f"{route.port}, but {e}. Clear the route to run the job here.") from e
    except peer_routing.PeerWouldRecord as e:
        raise JobError(
            f"'{route.model}' is routed to another localm instance, but {e}; this "
            f"localm records chat in {mode.value} mode, so the job was not sent "
            "there. Clear the route to run it here.") from e
    base = peer_routing._peer_url(route, "/v1")
    eng = HttpEngine(base, token=route.api_key or None,
                     model=route.peer_model or route.model,
                     display_name=route.model, pin_model=True,
                     session_mode=mode.value)
    eng.active_requests = 0
    eng.unloading = False
    return eng


def _default_chat_model() -> Optional[str]:
    """The model an unnamed chat/memory job runs on absent any routing: the
    configured default, else the first auto-chat-eligible registered model,
    else None."""
    from localm.config import load_config, load_registry
    cfg = load_config()
    name = cfg.get("default_model") or cfg.get("model")
    if name:
        return name
    from localm.model_manager import auto_chat_candidates
    return next(iter(auto_chat_candidates(load_registry())), None)


def _headless_routed_model(job: Job, *, notes: Optional[list] = None) -> Optional[str]:
    """The model a headless (no server loop) chat/memory job loads: the same
    capability routing ``_served_engine`` and an in-process ``localm run
    --no-server`` apply. A chat job needing structured tool calls (web access
    on), or a longer conversation than the current model was trained for, is
    routed to an installed model that has it. A job's own ``model`` is always
    the one used. A candidate is sized as the server sizes one
    (``http_server.routing_fit_assessor``), so a model that would unload one
    already loaded here, read its weights from disk or not fit at all is not
    chosen; the job then runs on the current model and the suggestion is
    appended to *notes*."""
    from localm.inference import capability_routing as cr
    from localm.inference import http_server as hs
    current = job.model or _default_chat_model()
    required = []
    if job.task_kind == "chat" and _uses_web(job):
        required.append("tool_use")
    needs = cr.request_needs(
        [{"role": "user", "content": job.prompt or ""}], required=required)
    decision = cr.plan_route(current, needs, pinned=bool(job.model),
                             fit=hs.routing_fit_assessor(), mode=cr.configured_mode())
    note = _routing_note(decision)
    if note:
        logger.info("jobs: %s", note)
        if notes is not None:
            notes.append(note)
    return decision.resolved


def _load_engine(model: Optional[str]) -> tuple[Optional[object], bool]:
    """Resolve an inference Engine for *model* (or the active/first registered
    model). Returns ``(engine, reused)``:

      * ``reused=True`` only when the returned engine IS the live server's shared
        engine (``http_server._engine``), which the runner must never unload. The
        fact is decided HERE, at the reuse branch, so ``run_job`` never re-derives
        ownership with a second, racy read of ``_engine``.
      * ``reused=False`` for a genuinely fresh engine the runner loaded itself (safe
        to unload after the run) - it is never registered in the server's engine
        table, so nothing else can reach or pin it.
      * ``(None, False)`` when no model can be resolved."""
    from localm.config import load_config, load_registry
    from localm.inference.engine import Engine
    from localm.model_manager import get_model_info, unregistered_model_error

    name = model

    # Re-check the job's model name at RUN time, not only at the API write: rows
    # persisted by an older build are still on disk, and the scheduler runs them
    # unattended.
    #
    # Runs FIRST, ahead of the live-engine reuse and VRAM branch below, which can
    # call _evict_shared_engine_for_media and unload the live chat engine before any
    # name is resolved.
    _bad = unregistered_model_error(name)
    if _bad:
        raise JobError(_bad)

    _live = None
    try:
        from localm.inference.http_server import _engine as _live
        if _live is not None and _live.loaded and (not name or _live.display_name == name):
            return _live, True    # reuse the shared engine - no VRAM cost, no load
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("jobs: live-engine reuse skipped (%s); loading a fresh engine instead", e)
        _live = None

    if not name:
        cfg = load_config()
        name = cfg.get("default_model") or cfg.get("model")
    if not name:
        from localm.model_manager import auto_chat_candidates
        # Auto-pick the first chat-eligible model; skip a type='unknown' model. It
        # stays runnable when a job explicitly configures default_model/model above.
        name = next(iter(auto_chat_candidates(load_registry())), None)
    if not name:
        return None, False
    info = get_model_info(name)
    if info is None:
        raise JobError(
            f"The model '{name}' was not found. Add it again on the Models page, or "
            "remove this job and add it with another model.")
    model_path, display_hint = info
    eng = Engine(str(model_path), display_name=(name if model else display_hint))
    eng.preflight()

    try:
        if _live is not None and _live.loaded:
            # Unload the live engine through the server loop when VRAM is tight; the
            # ceiling is the one switch_engine's eviction gate uses.
            from localm import vram as _vram
            from localm.discover import vram_capacity_joined
            from localm.inference.engine import _is_gguf
            free = vram_capacity_joined(llama=_is_gguf(str(model_path)))[0].get("free")
            est = _vram.media_estimate_bytes("chat")
            if _vram.should_swap_for_media(free, est):
                _evict_shared_engine_for_media(_live)
    except Exception as e:
        # Best-effort VRAM gate: a failure falls through to the load, cause logged.
        from localm.debuglog import logger as _dbg
        _dbg.debug("jobs: VRAM gate skipped (%s); loading a fresh engine instead", e)
    eng.load()
    return eng, False   # freshly loaded by the runner - owned, safe to unload after


# --------------------------------------------------------------------------- #
#  memory (auto-synthesis)                                                     #
# --------------------------------------------------------------------------- #

def _run_memory(job: Job, *, engine=None) -> str:
    """Distil durable user facts from recent sessions into the assistant memory
    file, using the model. The privacy gate lives inside synthesize_memory (it
    skips with a clear status in privacy mode, never a silent success). Returns a
    human-readable summary saved as the job result. Raises RuntimeError when a
    model call failed during synthesis, so the job is recorded as an error."""
    # The memory plugin is reached only while it is installed and enabled; a
    # disabled plugin, or one whose module cannot import, gives a clear job result.
    from localm.plugins.lookup import plugin_api
    try:
        memory = plugin_api("memory", "plug")
    except Exception as e:
        return f"Memory is unavailable, so nothing was consolidated: {e}"
    synthesize_memory = memory.synthesize_memory
    eng = engine
    if eng is None:
        raise JobError(_NO_MODEL)

    from localm.inference.background_generation import (
        BackgroundYield, background_complete)
    from localm.textnorm import strip_think

    live = _current_live_run()

    def complete(prompt: str) -> str:
        _raise_if_revoked()
        raw = background_complete(
            eng, prompt, yield_to_foreground=True,
            stop_requested=None if live is None else live.stop_event.is_set).strip()
        _raise_if_revoked()
        # strip_think: memory must never ingest the reasoning channel.
        return strip_think(raw).strip()

    # Pin the engine busy and touch its activity clock for the WHOLE synthesis pass
    # (synthesize_memory can call complete() several times), so idle-unload cannot
    # unload it mid-run.
    from localm.audit import memory_learns
    from localm.inference.http_server import driving_engine
    principal = _memory_of(job)
    try:
        with driving_engine(eng):
            result = synthesize_memory(complete, principal=principal, by_itself=memory_learns(),
                                       owner_chats=_memory_of(job, chosen=False) is None)
    except BackgroundYield:
        return ("memory synthesis stopped: a chat request was waiting for the model. "
                "It will run again at the next scheduled time.")
    if result.get("status") == "skipped":
        raise _Skipped(result.get("warning") or memory.skipped_because(result.get("reason")))
    if result.get("status") == "error":
        raise JobError("Memory synthesis failed: "
                       + memory._model_failed_detail(result))
    # A contradiction to a saved (user-typed) fact waits as a suggested correction to
    # review in the memory panel, never silently applied or dropped. Reports the TOTAL
    # pending, not just this run's new ones.
    pending = result.get("pending", result.get("proposed", 0))
    suffix = ("\n%d suggested correction(s) to your saved facts await review in the "
              "memory panel" % pending) if pending else ""
    if result.get("warning"):
        suffix += "\n" + result["warning"]
    facts = result.get("facts") or []
    if not facts:
        return "memory synthesis: no new durable facts found" + suffix
    return ("memory synthesis: added %d fact(s):\n" % result["added"]) + \
           "\n".join(f"- {f}" for f in facts) + suffix


# --------------------------------------------------------------------------- #
#  rag (scheduled folder re-sync)                                              #
# --------------------------------------------------------------------------- #

def _rag_embed_fn():
    """The embedding callable a re-sync indexes with, or None when no embedding
    model is available (the collection then indexes lexical-only, exactly like
    ``rag add`` without ``--embed``).

    Resolved in-process from the shared embedder singleton rather than over HTTP,
    so a re-sync works under ``localm job run`` with no server up. ``embed_texts``
    is NOT used: it returns None when unavailable, and ``add_paths`` cannot consume
    that.

    Runs on the runner's worker thread, never the event loop: resolving the
    embedder can trigger a VRAM swap, which must not block the loop."""
    try:
        from localm.inference.embedder import embed_with, get_embedder
        emb = get_embedder()
        return (lambda texts: embed_with(emb, texts)) if emb is not None else None
    except Exception as e:
        from localm.inference.load_lease import LoadBusyError
        if isinstance(e, LoadBusyError):
            logger.warning("jobs: the embedding model is not loaded yet (%s); "
                           "re-syncing lexical-only", e)
        else:
            logger.debug("jobs: rag embedder resolution failed (%s); "
                         "re-syncing lexical-only", e)
        return None


def _run_rag(job: Job) -> str:
    """Re-sync a knowledge collection against the folders it was indexed from.

    Reuses the incremental index wholesale (``Collection.resync`` -> the same
    ``add_paths`` hash-skip path an interactive add uses), so an unchanged file
    costs a hash and nothing else, and reports what the run actually did.

    No CHAT model is loaded: a re-sync needs neither the format tie-break nor
    image description. It does resolve the shared EMBEDDER, which on a tight card
    can itself evict a resident chat model (embedder._maybe_swap_for_embedder ->
    vram.evict_chat_for_embedder), so this must run off the event loop.

    Confinement: the run passes the creating key's indexing policy
    (``indexing_policy(key_roots=...)``: the global policy for the owner and for a
    key without ``rag_roots``), so it never indexes a path an interactive add by
    that key would refuse, including a root that has since fallen outside the
    allowed folders; what was indexed from there stays as it is. Only the owner's job reads
    key and password files again. Deletion is non-destructive by design (see
    ``Collection.resync``).

    Privacy: a collection is explicit user data and is written in every session
    mode; this path adds no session trace of its own."""
    from localm import models_folder
    from localm.media import gallery
    from localm.rag import Collection, CollectionLockedError, NotThere, OnlyReads
    from localm.rag._store.leftout import only_owner_is_told
    from localm.rag.store import indexing_policy, may_use, may_write

    models_folder.set_data_file_owners(gallery.DataFileOwners)
    name = (job.collection or "").strip()
    if not name:
        raise JobError("This rag job has no collection. Remove it and add it again with one.")
    coll = Collection(name)
    sender = None if _created_by_owner(job) else job.owner
    coll.for_key = sender
    none = f"There is no collection '{name}'. Create it on the Knowledge page, or remove this job."
    if not coll.exists() or not coll.is_shown_to(sender):
        raise JobError(none)
    if not may_write(coll.name, sender):
        raise JobError(str(OnlyReads()))
    key_roots = _creator_rag_roots(job)
    if key_roots is None:
        raise JobRefused(
            "The key that created this job could not be re-confirmed at run "
            "time, so the job was not run")
    docs = coll.documents()
    if not docs and not coll.roots() or docs and coll.hidden_from(sender).issuperset(docs):
        return (f"'{name}' has nothing to re-sync: no indexed folders and no "
                f"documents. Index a folder first "
                f"(localm rag add {name} <folder>).")

    had_vectors = bool(coll.stats().get("has_vectors"))
    embed_fn = _rag_embed_fn()
    lines: list = []
    # A key other than the owner's is told names, and texts without paths.
    name_of, said = coll.told_for(sender)

    live = _current_live_run()

    def _progress(t, **_) -> None:
        if live is not None:
            live.raise_if_ended()
        if not may_use(coll.name, sender):
            raise JobRefused(none)
        if not may_write(coll.name, sender):
            raise JobRefused(str(OnlyReads()))
        lines.append(t)

    owner = _created_by_owner(job)
    try:
        result = coll.resync(embed_fn=embed_fn,
                             policy=indexing_policy(key_roots=key_roots, owner=owner, sender=sender),
                             on_progress=_progress, sender=sender)
    except NotThere as e:
        raise JobError(none) from e
    except OnlyReads as e:
        raise JobError(str(e)) from e
    except CollectionLockedError as e:
        # Another localm process (or a hand-run `localm rag add|resync`) holds this
        # collection. The scheduled tick waits a bounded time and then stands down,
        # recorded as an error rather than a quiet success. The next tick re-walks the
        # same folders.
        raise JobError(f"{said(str(e))} The next scheduled run will pick this up.") from e
    told = coll.folders_for(sender)
    result["roots"] = told
    for kind in ("unavailable_roots", "blocked_roots"):
        result[kind] = [r for r in result[kind] if r["root"] in told or r.get("own") in told]
    skipped = result["unavailable_roots"] + result["blocked_roots"]
    roots_gone = [r for r in result["unavailable_roots"] if "own" not in r]
    roots_left = [r for r in skipped if "own" not in r]
    looked_at = any(result[k] for k in ("added", "updated", "skipped", "failed", "not_indexed")) or bool(key_roots) and any(
        not only_owner_is_told(p, result["owner_only"], result["shown"]) for p in (*result["missing"], *result["restored"]))
    if result["roots"] and len(roots_left) >= len(result["roots"]) and not looked_at:
        why = "; ".join(f"{name_of(r['root'])}: {said(r['reason'])}" for r in skipped[:5])
        gone = (" If they are gone for good, localm removes them under \"info\" in the row of the collection "
                "on the Knowledge page.") if roots_gone else ""
        raise JobError(
            f"Nothing was synced: every indexed folder of '{name}' was "
            f"skipped, so nothing under it was indexed or flagged ({why}).{gone}")
    return _format_rag_result(name, result, lines,
                              embedded=embed_fn is not None,
                              had_vectors=had_vectors, owner=owner, name_of=name_of, said=said)


def _format_rag_result(name: str, result: dict, lines: list, *,
                       embedded: bool, had_vectors: bool, owner: bool = False,
                       name_of: Callable = str, said: Callable = str) -> str:
    """Render a re-sync result as the job's output.

    Every degrade is stated, not implied: a skipped root, a flagged-missing
    document, a document removed from the index, a per-file failure, a vectors.json the store found corrupt or stale,
    and new documents indexed WITHOUT embeddings into a collection that had
    semantic search, which pushes vector coverage down and can drop the whole
    collection to BM25.

    Without *owner* the text is for another key: the documents only the owner is told of
    (``only_owner_is_told``) are neither named nor counted, nor are all chunks, and it does
    not say that there are some. *name_of* writes a document or folder path, *said* an
    error or progress text (``Collection.told_for``)."""
    from localm.rag._store.leftout import only_owner_is_told
    from localm.rag._store.types import count_noun
    out = [f"re-synced '{name}': {result['added']} added, "
           f"{result['updated']} updated, {result['skipped']} unchanged - "
           + (f"{count_noun(result['chunks'], 'chunk')} over " if owner else "")
           + f"{len(result['roots'])} folder(s)"]
    owner_only, shown = result.get("owner_only") or set(), result.get("shown") or set()

    def told(items: list, path=lambda item: item) -> list:
        """The *items* this text may name."""
        return [i for i in items if owner or not only_owner_is_told(path(i), owner_only, shown)]

    missing, restored, pruned = (told(result[k]) for k in ("missing", "restored", "pruned"))
    still_gone = sorted({*missing, *told(result.get("still_missing") or [])})
    if still_gone:
        newly = len(missing)
        out.append(f"{len(still_gone)} document(s) are no longer on disk"
                   + (f" ({newly} flagged by this run)" if newly else "")
                   + f". They are FLAGGED, not removed, so nothing is lost if "
                     f"this was temporary; remove them from the collection "
                     f"yourself when you are sure ('localm rag resync {name} "
                     f"--prune-missing'):")
        out.extend(f"  missing: {name_of(p)}" for p in still_gone[:10])
        if len(still_gone) > 10:
            out.append(f"  ... and {len(still_gone) - 10} more "
                       f"('localm rag docs {name}' lists them)")
    if restored:
        out.append(f"{len(restored)} previously missing document(s) "
                   f"are back.")
    if pruned:
        out.append(f"{len(pruned)} document(s) removed from the index "
                   f"(file gone, or under a credential folder):")
        out.extend(f"  pruned: {name_of(p)}" for p in pruned[:10])
    for kind, left in (("unavailable_roots", "nothing under it was indexed or flagged"),
                       ("blocked_roots", "no new file was taken from it")):
        for r in result[kind]:
            others = len(told(r.get("not_looked") or []))
            if r.get("parts"):
                out.append(f"folder {name_of(r['root'])}: only the folders of this key in it were looked at"
                           + (f"; {count_noun(others, 'other document')} in it not" if others else ""))
                continue
            out.append(f"skipped folder {name_of(r['root'])}: {said(r['reason'])} ({left}"
                       + (f"; {count_noun(others, 'document')} in it not looked at" if others else "") + ")")
    not_indexed = told(result.get("not_indexed") or [], lambda i: i["path"])
    failed = told(result["failed"], lambda f: f["path"])
    if not_indexed:
        from localm.rag._store.types import not_indexed_summary
        out.append(f"{len(not_indexed)} skipped (nothing to index):")
        out.extend(f"  {line}" for line in not_indexed_summary(
            [{**i, "path": name_of(i["path"])} for i in not_indexed]))
    if result.get("new_left_out_keys"):
        # No names and no number.
        out.append("New files that look like keys, passwords or certificates were "
                   "left out. The Knowledge page lists them under Info.")
    if failed:
        out.append(f"{len(failed)} file(s) failed:")
        out.extend(f"  {name_of(f['path'])}: {said(f['error'])}" for f in failed[:10])
    if result.get("vector_degrade_reason"):
        out.append(
            f"NOTE: semantic search is degraded on this collection: "
            f"{said(result['vector_degrade_reason'])}. The stored vector index was "
            f"left in place, not deleted - rebuild it with "
            f"'localm rag repair {name} --embed'.")
    if not embedded and had_vectors and (result["added"] or result["updated"]):
        out.append(
            "NOTE: no embedding model was available, so the newly indexed "
            "documents have no vectors while the rest of this collection does. "
            "Semantic search degrades as that gap grows - run "
            "'localm setup-embeddings' and re-sync again to close it.")
    # The per-file progress lines carry store-level degrades (an embedder that raised
    # mid-run, a non-finite vector) that would otherwise be dropped.
    degrades = [t for t in lines if t.startswith("embeddings")]
    out.extend(f"NOTE: {said(t)}" for t in dict.fromkeys(degrades))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
#  coder (best-effort)                                                         #
# --------------------------------------------------------------------------- #

def shell_authorized(job: Job) -> tuple[bool, bool]:
    """``(may, by_owner_key)``: whether *job*'s authorization for programs holds now
    (:func:`_shell_still_authorized` says how), and whether that was just shown by
    the owner key's value, which the job does not have on record yet. Changes nothing."""
    if job.owner is None or getattr(job, "owner_is_owner_key", False):
        return True, False
    from localm import scopes as S
    from localm.auth import _hash_key, _legacy_owner_identity, get_api_key, scopes_for_key_hash
    owner_key = get_api_key()
    # Both the CURRENT derived identity and the LEGACY unsalted digest count as a
    # match. This is an IDENTITY comparison against an already-resolved owner key, not
    # an authentication step: the owner key itself is verified by plaintext compare
    # against auth.key.
    if owner_key and job.owner in (_hash_key(owner_key),
                                   _legacy_owner_identity(owner_key)):
        return True, True
    return S.grants(scopes_for_key_hash(job.owner) or set(), S.CODER_FULL), False


def _shell_still_authorized(job: Job) -> bool:
    """Re-validate a shell-opt-in job's authorization at RUN time, so a revoked or
    expired key, or one without ``coder:full`` any more, cannot keep an unattended
    scheduled job running with elevated access forever.

    ``job.owner`` is the sha256 key hash ``principal_id()`` stamps at creation
    (store.py) - the same value ``auth.key_hash_live()`` checks for a cookie
    session. Two cases need no re-check: a job with no owner (no privileged key was
    needed at creation, so there is no key whose liveness matters), and a job
    created by the OWNER key itself (the owner key is not a keystore entry and is
    not revocable or expirable the way a scoped key is). Any other owner hash must
    still resolve to a live (unrevoked, unexpired) keystore key that holds
    ``coder:full``, or the run is downgraded to restricted.

    The owner case is decided by the ``owner_is_owner_key`` flag STAMPED AT
    CREATION, not by comparing key values here: once the owner ROTATES the key, a
    value comparison against the new key fails and ``key_hash_live`` of the old hash
    says "not live", which would strip elevated access from the owner's own
    scheduled jobs. The distinction cannot be recovered at run time: revocation
    deletes the keystore record, so a revoked scoped key and a rotated-away owner
    key both hash to nothing. The key-value comparison is kept only as the
    back-compat path for jobs persisted before the flag existed (they load with it
    False)."""
    may, by_owner_key = shell_authorized(job)
    if by_owner_key:
        # The owner key still holds the value the job was stamped with, so this run
        # proves the job is the owner's. A one-time write per job.
        _remember_owner_key_job(job)
    return may


def _created_by_owner(job: Job) -> bool:
    """True for a job with no owner (open mode) or one created by the owner key,
    stamped or still matching the current owner key (which stamps it)."""
    if (getattr(job, "owner", None) is None
            or getattr(job, "owner_is_owner_key", False)):
        return True
    from localm.auth import _hash_key, _legacy_owner_identity, get_api_key
    owner_key = get_api_key()
    if owner_key and job.owner in (_hash_key(owner_key),
                                   _legacy_owner_identity(owner_key)):
        _remember_owner_key_job(job)
        return True
    return False


def _memory_of(job: Job, *, chosen: bool = True) -> Optional[str]:
    """Whose chat memory *job* works on: None (the owner's) for a job of the owner, else
    what ``auth.memory_of`` says of the creating key (*chosen* as there)."""
    from localm.auth import memory_of
    return None if _created_by_owner(job) else memory_of(job.owner, chosen=chosen)


def _payer(job: Job):
    """Whose Claude and OpenAI keys *job*'s run may spend
    (``providers.Payer``): the owner's for an ownerless or owner-key job, else
    the creating key's."""
    from localm.plugins.coder.providers import OWNER, Payer
    return OWNER if _created_by_owner(job) else Payer(job.owner)


def coder_mode(job: Job, cwd):
    """The session mode a coder run of *job* in *cwd* has: today's unattended mode, or
    the one the job was set up in when that is more private."""
    from localm.audit import SessionMode, effective_unattended_mode, most_private, parse_mode
    mode = effective_unattended_mode("coder", cwd=cwd)
    if job.session_mode is None:
        return mode
    try:
        return most_private(mode, parse_mode(str(job.session_mode)))
    except ValueError:
        return SessionMode.PRIVACY


def reviewer_key_source(job: Job, changes: Optional[dict] = None) -> Optional[str]:
    """Whose key *job*'s review spends: "own", "saved", "env" (owner's) or None."""
    changes = changes or {}
    shapes = ((job.task_kind, job.allow_shell),
              (changes.get("task_kind", job.task_kind),
               changes.get("allow_shell", job.allow_shell)))
    if not any(kind == "coder" and shell for kind, shell in shapes):
        return None
    from localm.config import load_config
    cfg = load_config()
    reviewer = str(cfg.get("coder_reviewer") or "").strip().lower()
    if not cfg.get("coder_review") or reviewer not in ("openai", "anthropic"):
        return None
    from localm.plugins.coder.providers import saved_key
    key = saved_key(reviewer, _payer(job))
    return key.source() if key() else None


def _creator_rag_roots(job: Job) -> Optional[list]:
    """The creating key's RAG folder allowlist: ``[]`` for an owner or open-mode
    job and for a key with none, the key's ``rag_roots`` otherwise, or None when
    the creating key cannot be re-confirmed."""
    if _created_by_owner(job):
        return []
    from localm.auth import rag_roots_for_key_hash
    return rag_roots_for_key_hash(job.owner)


def _creator_refusal(job: Job) -> Optional[str]:
    """None when *job* may run, else why it must not.

    A job with no owner (open mode) or created by the owner key runs. Any other
    job needs its creating key to still exist and to hold ``jobs`` and the scope for
    the job's task kind; a revoked or expired key, an unreadable keystore, or a key whose
    scopes were narrowed all refuse the run."""
    if _created_by_owner(job):
        return None
    from localm import scopes as S
    from localm.auth import scopes_for_key_hash
    held = scopes_for_key_hash(job.owner)
    if held is None:
        return ("The key that created this job could not be re-confirmed at "
                "run time (it may have been revoked or expired, or - if it was "
                "the owner key - simply rolled since; run or edit the job as the "
                "owner to repair it), so the job was not run")
    for required in ("jobs", TASK_KIND_SCOPES.get(job.task_kind)):
        if required is not None and not S.grants(held, required):
            return (f"The key that created this job no longer holds the "
                    f"{required!r} scope, so the job was not run")
    return None


def _cwd_trusted(job: Job) -> bool:
    """True when this job's CREATOR was allowed to choose an arbitrary working
    directory, i.e. the owner (or a ``coder:full`` / ADMIN key) rather than a plain
    ``jobs``-scoped key.

    Re-derived at RUN time rather than stamped, so a key whose scopes are narrowed,
    or which is revoked or expires, loses its arbitrary-cwd freedom on the next
    tick. Four positives, in cost order:

    - no owner at all: a tokenless / open-mode creation, which IS the loopback
      owner (``_caller_can_allow_shell`` returns True with no key configured), so
      there is no lesser principal to confine;
    - the ``owner_is_owner_key`` stamp: the owner key or an owner session created
      it. This is the one case re-derivation cannot reach, because after a key roll
      the recorded hash matches nothing;
    - the recorded principal still IS the owner key by value (covers a job created
      before the stamp existed, while the key has not rolled);
    - the recorded principal is a live keystore key holding ADMIN or coder:full.

    Anything else - notably a live ``jobs``-only key, and any hash that resolves to
    nothing - is untrusted, and ``_run_coder`` confines it to the project root.
    Fails CLOSED: ``scopes_for_key_hash`` returns None when the keystore cannot be
    read, and None is not a grant."""
    if job.owner is None:
        return True
    if getattr(job, "owner_is_owner_key", False):
        return True
    from localm import scopes as S
    from localm.auth import (_hash_key, _legacy_owner_identity, get_api_key,
                             scopes_for_key_hash)
    owner_key = get_api_key()
    if owner_key and job.owner in (_hash_key(owner_key),
                                   _legacy_owner_identity(owner_key)):
        return True
    held = scopes_for_key_hash(job.owner)
    return held is not None and S.grants(held, S.CODER_FULL)


def _remember_owner_key_job(job: Job) -> None:
    """Persist ``owner_is_owner_key`` on a legacy job just proven to be the owner's
    (best-effort).

    Failing to persist is not fatal - this run is authorized either way, and the
    next run re-proves it the same way - so it must not break the job. It is not
    silenced either: a job that keeps failing to persist stays exposed on the next
    key roll, and that has to be discoverable.
    """
    job.owner_is_owner_key = True
    try:
        JobStore().update(job.id, owner_is_owner_key=True)
    except (KeyError, OSError, RuntimeError, ValueError) as e:
        logger.debug("jobs: could not persist the owner-key stamp for job %s "
                     "(%s); it will be re-derived on the next run", job.id, e)


def _project_mode_error(cwd: Path) -> Optional[str]:
    """A refusal message when the ``.localcoder/config.toml`` nearest *cwd*
    sets a ``mode`` that is not privacy, log or full, else None. A config that
    cannot be read or found (an unsearchable project folder) is left to
    ``effective_unattended_mode``, which resolves it to privacy and warns."""
    from localm.audit import parse_mode
    from localm.plugins.coder.project_config import (
        ProjectConfigUnreadable,
        find_project_config,
        load_project_config,
    )
    try:
        pmode = load_project_config(cwd).get("mode")
    except (ProjectConfigUnreadable, OSError):
        return None
    if pmode is None:
        return None
    try:
        parse_mode(str(pmode))
    except ValueError as e:
        where = find_project_config(cwd) or cwd
        return (f"The project config {where} sets an invalid mode: {e}. Fix it "
                "so the job runs with the mode the project asks for.")
    return None


def _run_coder(job: Job, *, engine=None) -> str:
    """Run a coder Agent for the prompt in the job's cwd. Best-effort: requires
    the coder plugin and a reachable backend. Honours the current privacy mode
    for any session trace the agent would write.

    The agent always talks to an OpenAI-compatible HTTP endpoint, so a job run
    needs a localm server (``self_url``) reachable; without one this raises and
    the run is recorded as an error (never crashing the tick)."""
    from localm.plugins.builtin.jobs.store import cwd_unc_error

    # AUTHORITATIVE check, re-validated at RUN time and not only at the write: a row
    # persisted by an older build is still on disk, and the autonomous scheduler tick
    # runs it unattended. Shares cwd_unc_error's wording with the write-time checks.
    # Checked on the RAW string, before any Path object is built: Path.is_dir() and
    # .resolve() below dial SMB and auto-authenticate for a UNC target on Windows.
    _bad_cwd = cwd_unc_error(job.cwd)
    if _bad_cwd:
        raise JobError(_bad_cwd)

    # WHO chose this cwd, not just what SHAPE it is. cwd_unc_error above rejects
    # UNC/device syntax for everyone and says nothing about authority. As in the coder
    # route for a restricted caller, the requested cwd is ignored and the project root
    # forced.
    cwd_confined = not _cwd_trusted(job)
    if cwd_confined:
        from localm.instances import resolve_root_dir
        # The same project root the coder route uses via app.state.root_dir; the
        # runner has no request or app to read it from, so it resolves it the same way
        # that value was produced.
        requested, job_cwd = job.cwd, resolve_root_dir()
    else:
        requested, job_cwd = job.cwd, job.cwd

    from localm.plugins.coder.data_guard import project_path
    cwd = project_path(Path(job_cwd or ".").expanduser())
    if not cwd.is_dir():
        raise JobError(
            f"The working folder of this job does not exist or is not a folder: {job_cwd}. "
            "Create it, or remove this job and add it with another one.")
    if cwd_confined and requested and Path(requested).expanduser() != cwd:
        # Never a silent degrade: the job asked to run somewhere it is not allowed to,
        # so the substitution is logged and carried in the job's own output.
        logger.warning(
            "job %s requested a working directory its creating key is not "
            "allowed to choose; running in the project root instead. Re-create "
            "the job with the owner key or a coder:full key to choose a "
            "directory.", job.id)

    from localm.plugins.coder.demands import project_demands, unreadable
    from localm.plugins.coder.hooks import ToolHooks
    from localm.plugins.coder.project_config import ProjectConfigUnreadable
    from localm.plugins.coder.runner import DEFAULT_MAX_TURNS
    try:
        demands = project_demands(cwd)
    except ProjectConfigUnreadable as e:
        raise JobError(unreadable(e)) from e
    backend = _coder_backend(job)
    # Resolved with the job's project dir, where a .localcoder/config.toml mode can
    # only reduce what the run persists. An invalid project mode is refused, as
    # the one-shot coder runner refuses it.
    _bad_mode = _project_mode_error(cwd)
    if _bad_mode:
        raise JobError(_bad_mode)
    mode = coder_mode(job, cwd)

    # Safe-by-default: an unattended scheduled run has nobody to approve a destructive
    # tool, so it runs RESTRICTED (read plus confined edit, no run_shell, no network,
    # no sub-agents) unless the owner explicitly opted this job into the full
    # shell-capable coder. Restricted hard-refuses run_shell and fetch_url at
    # dispatch. A stored allow_shell flag is re-validated against the OWNING key's
    # live state on every run.
    allow_shell = bool(getattr(job, "allow_shell", False))
    downgraded = allow_shell and not _shell_still_authorized(job)
    restricted = not allow_shell or downgraded
    if downgraded:
        # Never a silent degrade: the downgrade is reported in the log AND in the
        # run's own output. The run still proceeds restricted; a downgrade does not
        # fail the whole job.
        logger.warning(
            "job %s opted into shell, but %s; running RESTRICTED (no "
            "run_shell). Trigger a manual run or any edit as the owner to "
            "repair it automatically, or re-create it with a live key.",
            job.id, _SHELL_DOWNGRADE_REASON)

    from localm.plugins.coder.schedule_rights import only_files, starts
    if restricted and starts(job.prompt):
        raise JobError(_NOT_STARTED + (f" It was allowed to, but {_SHELL_DOWNGRADE_REASON}." if downgraded else ""))

    # A project may give a job fewer turns; more, or no limit, only once it is trusted.
    turns = demands.values.pop("max_turns", None)
    if turns is not None and not 0 < turns <= DEFAULT_MAX_TURNS:
        hooks = ToolHooks.load(cwd)
        if hooks is None or not (hooks.needs_trust() and hooks.trusted):
            turns = None
    from localm.plugins.coder import data_guard
    from localm.plugins.coder.agent import Agent
    if restricted and data_guard.in_data_folder(cwd):
        raise JobError(data_guard.PROJECT_IN_DATA)
    agent = Agent(
        backend,
        cwd.resolve(),
        auto_approve=True,        # unattended scheduled run: no interactive prompts
        mode=mode,
        scope=job.scope,
        restricted=restricted,
        server_side=True,
        payer=_payer(job),
        run_name="this scheduled job",
        hide_refused=only_files(job.prompt),
        max_turns=DEFAULT_MAX_TURNS if turns is None else turns,
        **demands.values,
    )
    from localm.plugins.coder.runner import unattended_network_setting
    from localm.plugins.coder.turn_limit import FOR_JOB
    agent.turn_limit_reader = FOR_JOB
    agent.knowledge_key = None if _created_by_owner(job) else job.owner or ""
    allow_web = not restricted and getattr(job, "allow_web", False) is True
    agent.taint_rearms_confirm = not allow_web
    agent.unattended_network = allow_web or unattended_network_setting()
    # A scheduled run has nobody to ask about its background jobs.
    agent.job_questions = False
    ended = False
    closed = False

    def close_agent() -> None:
        nonlocal closed
        close = getattr(agent, "close", None)
        if closed or not callable(close):
            return
        closed = True
        try:
            close()
        except Exception as e:
            # Surface, rather than silence, a failed cleanup. Best-effort: the job
            # result is unaffected.
            logger.warning("coder agent cleanup failed: %s", e)

    live = _current_live_run()
    if live is not None:
        live.agent = agent
        if live.revoked is not None:
            agent.cancel(live.revoked)
    # The reply is streamed although nothing shows it; a stop ends it between two
    # tokens.
    agent.stream_unseen = True
    import requests
    try:
        try:
            if live is not None and live.stopped:
                raise RunStopped()
            out = (agent.run_task(job.prompt) or "").strip()
        except requests.exceptions.ConnectionError as e:
            raise JobError(
                "A coder job runs through a localm server and none answered. "
                "Start one for this folder ('localm serve' or 'localm gui') "
                "and run the job again.") from e
        notes = []
        if downgraded:
            notes.append(f"[jobs] This job opted into shell execution, but "
                         f"{_SHELL_DOWNGRADE_REASON}, so it ran RESTRICTED: no "
                         f"run_shell. Trigger a manual run or any edit as the "
                         f"owner to repair it automatically, or re-create it "
                         f"with a live key.")
        if cwd_confined and requested and Path(requested).expanduser() != cwd:
            # Reported the same way as the note above. The requested path is echoed
            # back only in this job's own result, to the job's owner, never onto a
            # shared surface.
            notes.append("[jobs] This job requested a working directory its "
                         "creating key is not allowed to choose, so it ran in "
                         "the project root instead. Re-create it with the owner "
                         "key or a coder:full key to choose a directory.")
        if getattr(agent, "left_data_out", False) is True:
            notes.append("[jobs] LocaLM's data folder was left out of this run: "
                         "it ran without shell rights.")
        if isinstance(line := getattr(agent, "links_left_out", None), str):
            notes.append(f"[jobs] {line}")
        from localm.plugins.coder.demands import kept_note
        notes += [f"[jobs] {note}" for note in [
            *demands.mistakes, *([kept_note(demands.kept)] if demands.kept else [])]]
        if notes:
            joined = "\n\n".join(notes)
            out = f"{joined}\n\n{out}" if out else joined
        from localm.plugins.coder.runner import end_background_jobs
        ended = True
        job_lines = end_background_jobs(agent)
        if job_lines:
            text = "\n".join(f"[background job] {line}" for line in job_lines)
            out = f"{out}\n\n{text}" if out else text
        # Closed here so that a transcript that cannot be written is part of the output.
        close_agent()
        lost = getattr(agent, "transcript_error", None)
        if lost:
            out = f"{out}\n\n[transcript] not written: {lost}" if out else f"[transcript] not written: {lost}"
        if live is not None and live.stopped:
            raise RunStopped(out)
        denied = tuple(getattr(agent, "denied_unconfirmed", ()))
        from localm.plugins.coder.run_end import TESTS_FAIL, end_of
        if end_of(agent) == TESTS_FAIL:
            raise _TestsFail(out)
        if getattr(agent, "last_run_ok", True) is False:
            from localm.plugins.coder.runner import describe_denied
            raise JobError("The coder run did not finish its task.\n\n" + "\n\n".join(
                part for part in (out, describe_denied(denied)) if part))
        return out
    finally:
        if not ended:
            from localm.plugins.coder.runner import end_background_jobs
            end_background_jobs(agent)
        close_agent()


def _coder_backend(job: Job):
    """Build the HTTP backend the coder Agent talks to. Points at this machine's
    localm server.

    URL resolution, most-authoritative first: LOCALM_SELF_URL (the live server
    publishes its OWN bind coordinates here at scheduler start, so an auto-bumped
    port is honoured), else the configured port. The bearer is the owner key
    (the environment variable, else the persisted auth.key), else the
    discovered instance's own attach token in open mode, else the open-mode
    placeholder."""
    import os

    from localm.plugins.coder.backends.http import HTTPBackend

    self_url = os.environ.get("LOCALM_SELF_URL")
    entry = None
    if not self_url:
        # The instance registry knows the address AND the port the server is really
        # on; the configured port is only a guess, and the IPv4 loopback is wrong for
        # an IPv6-bound server. The guess is used only when there is no registry entry.
        try:
            from localm import instances
            from localm.config import home_dir
            from localm.peer_routing import attach_target_if_ours
            entry = attach_target_if_ours(instances.attach_target(
                home_dir(), instances.resolve_root_dir()))
            self_url = entry.get("base_url") if entry else None
        except Exception:
            entry = None
            self_url = None
    if not self_url:
        from localm.config import load_config
        port = load_config().get("port", 8642)
        self_url = f"http://127.0.0.1:{port}/v1"
    from localm.auth import resolve_bearer_token
    api_key = resolve_bearer_token(entry.get("token") if entry else None) or "localm"
    # self-connection: grammar sampling available
    # A job's own model is a pin. Without one, each request is answered by the
    # loaded model, or by an installed one with structured tool calls when the
    # loaded model lacks them.
    return HTTPBackend(self_url, model=job.model or "localm", api_key=api_key,
                       localm_server=True, model_pinned=bool(job.model),
                       required_capabilities=("tool_use",))
