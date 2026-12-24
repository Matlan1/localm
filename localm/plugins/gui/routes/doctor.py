# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI diagnostics routes: run localm's ACTIVE self-checks or the model scan and
read the result.

  POST /api/doctor/run  -> start the checks as a background JOB; {"job_id"}
  GET  /api/doctor      -> the last report, plus whether a run is in flight

COVERS only the five ACTIVE probes from ``localm.diagnostics``: the ones that go
and try something rather than read a version string. The rest of what ``localm
doctor`` prints - VRAM, the GPU list, the installed backend, plugin pip extras,
the ComfyUI hint, the Python version, package versions - has its own GUI form
(``/api/stats``, ``/api/gpus``, ``/api/backend``, the Plugins page,
``/api/comfy/managed-status``, ``POST /api/bug-report``).

The model integrity scan runs only when the POST body says
``{"scan_models": true}``: after the five checks (the counterpart of ``localm
doctor --scan-models``), or on its own with ``"self_checks": false`` as well (the
GUI's "Run model scan" button). Every other run leaves the models unscanned. A
scan on its own keeps its result apart from the self-checks' one: it is read back
under ``model_scan`` in ``GET /api/doctor``.

The aggregate verdict is therefore worded as a statement about THESE CHECKS,
never about the machine.

A JOB, NOT A BLOCKING CALL: a real run is ~20s on a healthy box and its worst
case is minutes (the ABI probe alone allows 120s, the venv probe 60s plus 30s
for pip). The child reports which check it has started, so the card can name the
one currently taking the time.

THE WORK RUNS IN A CHILD INTERPRETER: a fresh process, as a terminal ``localm
doctor`` is, so the two answers stay comparable, and one a deadline can kill
whole if a run overstays it. See ``diagnostics.run_report_isolated``.

SCOPES. Reading the last report is ``config:read``. STARTING a run is
``config:write``: it spawns processes and builds a throwaway venv, the same
scope other privileged non-config actions use (``/api/logs/export``,
``/api/comfyui/create-launcher``).
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from localm import config, diagnostics, scopes
from localm.debuglog import logger
from localm.model_manager import _entry_path, model_scan
from localm.pathscrub import map_strings
from localm.inference.http_server import (
    caller_grants, caller_is_operator, path_formatter, principal_id, require_scope,
)

# The job kinds, which ``has_running`` is keyed on. One run of either kind at a
# time.
_KIND = "diagnostics"
_SCAN_KIND = "model-scan"


def _blank_state() -> dict:
    """The state a server starts with: nothing has been run.

    NOT persisted across a restart: a diagnostic is a statement about this
    machine at the moment it ran."""
    return {"job_id": None, "started_at": None, "finished_at": None,
            "progress": None, "report": None, "scan_models": False, "again": None}


def _view(st: dict, running: bool, keys: tuple) -> dict:
    """One run's fields as the GET body carries them. *keys* are the checks it
    covers."""
    labels = {**diagnostics.CHECK_LABELS,
              diagnostics.MODEL_SCAN_KEY: diagnostics.MODEL_SCAN_LABEL}
    return {
        "running": running,
        "job_id": st["job_id"],
        "started_at": st["started_at"],
        "finished_at": st["finished_at"],
        # Only while something is in flight.
        "progress": st["progress"] if running else None,
        # Of a model scan: the last one that was made, until a new one is.
        "report": st["report"],
        # The model that this scan was asked to read anew.
        "again": st.get("again"),
        "covers": [{"key": k, "label": labels[k]} for k in keys],
    }


def _snapshot(app: FastAPI, jobs) -> dict:
    """The GET body: the last self-check run at the top level, the last model
    scan run on its own under ``model_scan``. ``running`` comes from the job
    manager.

    The worker thread writes these dicts while the event loop reads them here:
    one run at a time, so one writer. The three progress fields are stored as
    ONE object and swapped in a single assignment, so a reader gets a consistent
    triple."""
    st = getattr(app.state, "diagnostics_run", None) or _blank_state()
    scan = getattr(app.state, "model_scan_run", None) or _blank_state()
    included_scan = bool(st.get("scan_models"))
    keys = diagnostics.CHECK_KEYS + (
        (diagnostics.MODEL_SCAN_KEY,) if included_scan else ())
    body = _view(st, jobs.has_running(_KIND), keys)
    body["scan_models"] = included_scan
    body["model_scan"] = _view(scan, jobs.has_running(_SCAN_KIND),
                               (diagnostics.MODEL_SCAN_KEY,))
    return body


def _after_scan(report: diagnostics.DiagnosticsReport, before) -> diagnostics.DiagnosticsReport:
    """What to show after a model scan ended with *report*: that one, or when the scan could not
    be made, an error with the checks of the report *before* it (a dict, None for none)."""
    first = next((f for c in report.checks for f in c.findings), None)
    if first is not None and first.page.get("kind") == diagnostics.SCAN_FAILED:
        report = diagnostics.DiagnosticsReport(verdict=diagnostics.ERROR, error=f"{first.text} ({first.note})")
    if before and report.verdict == diagnostics.ERROR and not report.checks:
        report = replace(report, checks=diagnostics.DiagnosticsReport.from_dict(before).checks)
    return report


def _since_the_scan(model: dict, registry: dict) -> tuple[list, bool]:
    """The names now of the *model* a line is about (``Finding.page``), none once it is off the
    list, and whether its findings were acknowledged. It is the same model under another name
    (the entry keeps its ID), and another entry of its file is it while that has a problem."""
    names = []
    kept = False
    for name, entry in sorted(registry.items()):
        path = _entry_path(entry)
        same = isinstance(entry, dict) and entry.get("id") in model["ids"]
        if not same and not (path and Path(path) == Path(model["path"])):
            continue
        try:
            summary = model_scan.integrity_summary(entry, Path(path)) if path else None
        except Exception:  # noqa: BLE001 - the line then keeps its buttons, and Keep names the reason.
            logger.debug("could not read the integrity record of %s", name, exc_info=True)
            summary = None
        if same or model_scan.problem_state(summary):
            names.append(name)
            kept = kept or bool((summary or {}).get("acknowledged"))
    return names, kept


def _page_of(line: dict, registry: Optional[dict], lists: bool) -> dict:
    """What the page shows for the *line* of a model scan: its ``Finding.page`` with the names a
    model has now and what was done to it since (``done``: ``removed``, ``kept`` or ""; not
    known without a *registry*). Without *lists* its lists of names are left out."""
    page: dict[str, Any] = {k: v for k, v in line["page"].items() if k != "model"}
    page["text"] = page.get("text") or line["text"]
    if page["kind"] == diagnostics.SCAN_FAILED:
        page["text"] = model_scan.without_commands(page["text"])
    if model := line["page"].get("model"):
        now, kept = _since_the_scan(model, registry) if registry is not None else (model["names"], False)
        page["names"] = now or model["names"]
        page["text"] = f"model {', '.join(page['names'])}: {page['text']}"
        page["done"] = "removed" if not now else "kept" if kept and page["kind"] in ("problem", "check") else ""
    if not lists:
        page["box"] = [{"text": entry["text"]} for entry in page.get("box") or [] if entry.get("text")]
    return page


def _for_page(report: dict, lists: bool) -> dict:
    """*report* with the lines of the model scan as the page shows them (``_page_of``). A
    registry that cannot be read is read as an empty one, so its state is asked as well."""
    registry: Optional[dict] = config.load_registry()
    if not registry and config._read_json_state(config.REGISTRY_FILE, {})[1] == config.READ_UNREADABLE:
        registry = None
    checks = []
    for check in report["checks"]:
        if check["key"] == diagnostics.MODEL_SCAN_KEY:
            lines = [{**line, "page": _page_of(line, registry, lists)} if line.get("page") else line
                     for line in check["findings"]]
            if not lists:
                lines = [{**line, "text": line["page"]["text"], "note": ""} if line.get("page") else line for line in lines]
                lead = next((line["text"] for line in lines if line["status"] == check["status"]), check["summary"])
                check = {**check, "summary": lead}
            check = {**check, "findings": lines}
        checks.append(check)
    out = {**report, "checks": checks}
    if report.get("error"):
        out["error"] = model_scan.without_commands(report["error"])
    return out


def register(app: FastAPI, ctx) -> None:
    jobs = ctx.jobs
    app.state.diagnostics_run = _blank_state()
    app.state.model_scan_run = _blank_state()

    @app.get("/api/doctor",
             dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    def doctor_report_ep(request: Request):
        """The last self-check report and the last model scan report, or nulls
        where nothing has been run.

        Read-only and cheap: it runs no probe and starts no process, so a card
        may poll it while a run is in flight. Every string in a ``report`` is
        path-scrubbed (``http_server.path_formatter``) for a caller other than
        the local operator. ``model_scan`` says in ``may`` whether the caller may
        scan, remove models, keep them as they are and install the runtime; the lists of
        model names are left out for a caller who may not list models."""
        snap = _snapshot(request.app, jobs)
        scan = snap["model_scan"]
        lists, changes, runs = (caller_grants(request, s) for s in (
            scopes.MODELS_READ, scopes.MODELS_WRITE, scopes.CONFIG_WRITE))
        scan["may"] = {"remove": changes, "keep": changes and lists,
                       "scan": runs, "runtime": runs}
        if scan["job_id"] and not scan["running"] and scan["finished_at"] is None:
            scan["report"] = {"checks": [], **(scan["report"] or {}), "verdict": diagnostics.ERROR,
                              "error": "it was stopped before it was finished"}
        for view in (snap, scan):
            if view["report"] is not None:
                view["report"] = _for_page(view["report"], lists)
                if not caller_is_operator(request):
                    view["report"] = map_strings(view["report"], path_formatter(request))
        return snap

    @app.post("/api/doctor/run",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def doctor_run_ep(request: Request):
        """Run the self-checks, the model scan or both in a child interpreter,
        as a job.

        Optional JSON body, both values booleans: ``scan_models`` (default false)
        adds the model integrity scan, ``self_checks`` (default true) set to
        false leaves out the five active checks. Any other value, or both off,
        is a 400. ``scan_again`` names one registered model: only that one is read,
        anew, and the report shows the others by their stored results. It needs
        ``scan_models`` without ``self_checks``, and is a 404 for an unknown name and a
        409 when the file is not there or of a kind the scan does not check.

        Refuses (409) while one is already running. Returns the job id so a
        client can stream it; the structured result is read back from
        ``GET /api/doctor``, never parsed out of the job log."""
        raw = await request.body()
        scan_models = False
        self_checks = True
        again = None
        if raw.strip():
            try:
                body = json.loads(raw)
            except (ValueError, RecursionError):
                raise HTTPException(400, "The request body must be JSON.") from None
            if not isinstance(body, dict):
                raise HTTPException(400, "The request body must be a JSON object.")
            scan_models = body.get("scan_models", False)
            if not isinstance(scan_models, bool):
                raise HTTPException(400, "scan_models must be true or false.")
            self_checks = body.get("self_checks", True)
            if not isinstance(self_checks, bool):
                raise HTTPException(400, "self_checks must be true or false.")
            again = body.get("scan_again")
        if not self_checks and not scan_models:
            raise HTTPException(400, "Nothing to run: self_checks is false and "
                                     "scan_models is not true.")
        if again is not None and (not isinstance(again, str) or self_checks or not scan_models):
            raise HTTPException(400, "scan_again names one model, with scan_models true and self_checks false.")
        if again is not None:
            try:
                await run_in_threadpool(model_scan.names_to_scan_again, again)
            except LookupError as e:
                raise HTTPException(404, f"{e}.") from e
            except ValueError as e:
                raise HTTPException(409, f"{e}.") from e
        if jobs.has_running(_KIND) or jobs.has_running(_SCAN_KIND):
            raise HTTPException(
                409, "A diagnostics run or model scan is already in progress.")

        # Published BEFORE start_fn, which starts its thread immediately: if the
        # reset happened after, a fast run could have its result overwritten by
        # this module's own initialisation. The worker only ever fills fields
        # in; the one late write is job_id, which nothing depends on.
        state = _blank_state()
        state["started_at"] = time.time()
        state["scan_models"] = scan_models
        state["again"] = again
        before = None
        if self_checks:
            request.app.state.diagnostics_run = state
        else:
            before = state["report"] = request.app.state.model_scan_run["report"]
            request.app.state.model_scan_run = state

        def _work(job) -> bool:
            def _progress(key, label, done, total):
                # Both surfaces of the same fact: job.progress feeds
                # /api/activity and the job stream, the dict feeds this module's
                # own GET. ONE assignment, so a concurrent reader cannot see a
                # phase from this update beside a count from the last.
                job.progress(phase=label, done=done, total=total, unit="checks")
                state["progress"] = {"phase": label, "done": done, "total": total}

            def _started(proc) -> None:
                # Ends with the job when that is cancelled.
                job._proc = proc
                if job.cancel_requested:
                    proc.kill()

            report = diagnostics.run_report_isolated(on_progress=_progress,
                                                     scan_models=scan_models,
                                                     self_checks=self_checks, scan_again=again or "",
                                                     on_start=_started)
            job.raise_if_cancelled()
            if not self_checks:
                report = _after_scan(report, before)
            # finished_at BEFORE report, so a reader that can see the report can
            # always see when it landed. The reverse order leaves a window where
            # a finished report looks like it never finished.
            state["finished_at"] = time.time()
            state["report"] = report.as_dict()
            line = _job_line(report) if self_checks else _scan_job_line(report)
            job.push({"type": "line", "text": line})
            # The JOB failed only when the RUN could not be completed. A
            # report that ran and found a real fault is a successful run with a
            # failing verdict.
            return report.verdict != diagnostics.ERROR

        job = jobs.start_fn(_KIND if self_checks else _SCAN_KIND, _work,
                            owner=principal_id(request),
                            label="System diagnostics" if self_checks
                            else "Model scan")
        state["job_id"] = job.id
        return {"job_id": job.id}


def _scan_job_line(report) -> str:
    """One line for the job log of a model scan run on its own."""
    if report.verdict == diagnostics.ERROR:
        return f"model scan could not run: {report.error}"
    if report.verdict in (diagnostics.FAIL, diagnostics.WARN):
        return "model scan: needs attention"
    return "model scan: nothing needs attention"


def _job_line(report) -> str:
    """One line for the job log and the host console.

    Names the failing checks, not a count."""
    if report.verdict == diagnostics.ERROR:
        return f"diagnostics could not run: {report.error}"
    bad = [c.label for c in report.checks
           if c.status in (diagnostics.FAIL, diagnostics.WARN)]
    skipped = [c.label for c in report.checks if c.status == diagnostics.SKIPPED]
    not_run = f"; not run: {', '.join(skipped)}" if skipped else ""
    if not bad:
        ran = len(report.checks) - len(skipped)
        return (f"diagnostics: all {ran} active checks passed{not_run} "
                "(this covers the active probes only, not the whole system)")
    return "diagnostics: " + ", ".join(bad) + " need attention" + not_run
