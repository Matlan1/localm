# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup for another graphics card from the page.

  GET  /api/setup-card   what the parts of this install need for the card in the PC, and how
                         far a setup is
  POST /api/setup-card   ``{}`` makes the new parts ready beside the installed ones, as a job;
                         ``{"restart": true}`` exchanges them during a restart;
                         ``{"later": true}`` is "Not now"
                         ``{"moved": true}``: the news of ``localm.gpu_choice`` was read
                         ``{"alone": true}``: that the main GPU is the only card used is known
                         ``{"card": n}`` and ``{"all_cards": true}``: use this card, or every one,
                         in place of the chosen cards

Everything stays usable while the parts are made ready (``localm.card_setup``). Only the
restart asked for here exchanges them.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from localm import card_setup, discover, gpu_choice, scopes, selfcmd
from localm.config import home_dir
from localm.debuglog import logger
from localm.executor import get_plugin_executor
from localm.inference import http_server as hs


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")
    restart: bool = False
    later: bool = False
    moved: bool = False
    card: int | None = None
    all_cards: bool = False
    alone: bool = False


def _command(*args: str) -> str:
    """The last line ``localm setup-card`` with *args* prints. Can take seconds. Raises
    OSError and subprocess.SubprocessError."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    done = subprocess.run(selfcmd.argv("setup-card", *args, flags=("-X", "utf8")), timeout=300,
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          stdin=subprocess.DEVNULL, creationflags=flags, check=True)
    return (done.stdout.strip().splitlines() or [""])[-1]


def _state() -> dict:
    """What ``setup-card --state`` says. Raises as :func:`_command`, and ValueError."""
    try:
        return json.loads(_command("--state"))
    except RecursionError as e:
        raise ValueError("the answer is nested too deeply") from e


def _ends(jobs, own) -> dict:
    """How much a restart would end: replies, busy coder tasks and jobs other than *own* and
    the check of new models, which goes on after the restart."""
    from localm.model_manager.found_scan import JOB_KIND
    manager = hs._coder_session_manager
    coder = manager.list(is_owner=True, reap=False) if manager is not None else []
    return {"replies": sum(hs._has_requests_in_flight(e) for e in list(hs._engines.values())),
            "coder": sum(bool(s.get("busy")) for s in coder),
            "jobs": sum(r.get("status") == "running" and r.get("id") != own and r.get("kind") != JOB_KIND
                        for r in jobs.snapshot(visible=lambda _owner: True))}


def _log(job) -> str:
    """The last two lines *job* printed."""
    with job._sub_lock:
        lines = [e.get("text", "") for e in job._history if e.get("type") == "line"]
    return "\n".join(lines[-2:])


def _comfyui(jobs, command: list, owner):
    return jobs.start_cli("comfy-update", command, host_label="ComfyUI update", owner=owner)


def after_start(app: FastAPI) -> None:
    """Start ComfyUI's own update when the setup that the restart finished has one. A
    failure is logged."""
    data = card_setup.read()
    if not data.get("comfy") or data.get("now") or data.get("home") != str(home_dir()):
        return
    try:
        card_setup.discard(last=data.get("last"))
        app.state.card_setup["job"] = _comfyui(app.state.jobs, data["comfy"], data.get("owner"))
    except Exception:
        logger.warning("ComfyUI's update was not started", exc_info=True)


def register(app: FastAPI, ctx) -> None:
    jobs, lock = ctx.jobs, threading.Lock()
    state: dict = {"look": None, "looking": False, "job": None, "later": False, "of": None,
                   "comparing": False}
    app.state.card_setup = state

    def going():
        """The job that makes the parts ready, until its programs have ended."""
        job = state["job"]
        return job if job is not None and job.finished_at is None else None

    def look() -> None:
        try:
            state["look"] = _state()
            card_setup.hold()
        except (OSError, ValueError, subprocess.SubprocessError):
            state["look"] = {}
            logger.warning("could not tell what the graphics card needs", exc_info=True)
        finally:
            state["looking"] = False

    def compare() -> None:
        try:
            discover.settle_gpu_choice()
        finally:
            state["comparing"] = False

    def look_soon() -> None:
        """Look in a thread when nobody did yet, or a setup has ended or the runtime or its
        choice has changed since."""
        with lock:
            now = card_setup.looked_at()
            if state["of"] != now and not jobs.has_running("runtime-update"):
                state["look"] = None
            job = state["job"]
            if job is not None and job.finished_at is not None:
                state.update(job=None, look=None)
                if job.status not in ("done", "cancelled"):
                    at = (job._last_progress or {}).get("part")
                    card_setup.note_end(*(("exchange", "comfyui") if job.kind == "comfy-update"
                                          else ("prepare", at or "runtime")), _log(job))
            if state["look"] is None and not state["looking"]:
                state.update(looking=True, comparing=True, of=now)
                threading.Thread(target=look, daemon=True, name="card-look").start()
                threading.Thread(target=compare, daemon=True, name="card-numbers").start()

    @app.get("/api/setup-card", dependencies=[Depends(hs.require_scope(scopes.MODELS_READ))])
    async def setup_card_state(request: Request):
        """``{owner, judged, card, later, needed, running, ready, exchanging, ends, last, moved,
        comparing, choose, others, alone}``. While ``comparing``, ``moved`` may still get news. ``choose`` (owner only)
        has the cards that are there (``discover.cards_to_choose``) while every chosen one is missing,
        else it is null. ``others``: the numbers of the ticked cards that are there.
        ``alone`` (owner only): ``discover.main_card_alone()``.
        ``judged`` is False until the cards and parts were looked at, in the background;
        ``ends`` (what a restart would end) is the owner's only."""
        def answer() -> dict:
            look_soon()
            comparing, found, job = state["comparing"], state["look"], going()
            seen = found or {}
            progress = (job._last_progress or {}) if job else {}
            show, last = hs.path_formatter(request), card_setup.read().get("last")
            if last and last.get("detail"):
                last = {**last, "detail": show(last["detail"])}
            needed, owner = seen.get("needed"), hs.caller_is_operator(request)
            gone = discover.missing_cards() if owner else []
            return {"choose": discover.cards_to_choose() if gone else None, "others": gpu_choice.others(),
                    "alone": discover.main_card_alone() if owner and not comparing else None,
                    "owner": owner, "judged": found is not None, "comparing": comparing,
                    "card": seen.get("card"), "later": state["later"] or seen.get("later", False), "needed": needed,
                    "driver": seen.get("driver", ""), "moved": (gpu_choice.unseen() or gone) if owner else [],
                    "running": {**{k: progress.get(k) for k in ("part", "number", "of")},
                                "log": show(_log(job)) if owner else ""} if job else None,
                    "ready": card_setup.ready() if needed and not job else [],
                    "exchanging": hs.card_restart.is_set(),
                    "ends": _ends(jobs, job.id if job else None) if owner else None, "last": last}
        return await asyncio.get_running_loop().run_in_executor(get_plugin_executor(), answer)

    @app.post("/api/setup-card", dependencies=[Depends(hs.require_scope(scopes.CONFIG_WRITE))])
    async def setup_card_go(request: Request, body: _Body):
        """``{"status": ...}``: "started" and "running" (also with ``job_id``), "ready",
        "restarting", "later", "saved" or "nothing". Only the owner (403)."""
        if not hs.caller_is_operator(request):
            raise HTTPException(403, "Setting localm up for another graphics card requires an "
                                     "owner (admin) key: it replaces its runtime and PyTorch.")
        owner = hs.principal_id(request)

        def go() -> dict:
            if body.moved or body.alone:
                gpu_choice.answer() if body.moved else gpu_choice.answer_alone()
                return {"status": "saved"}
            if body.all_cards or body.card is not None:
                if not body.all_cards and body.card not in {c["number"] for c in discover.cards_to_choose()}:
                    raise HTTPException(409, f"GPU {body.card} is not there.")
                gpu_choice.choose(None if body.all_cards else body.card)
                discover.settle_gpu_choice()
                return {"status": "saved"}
            state["later"] = body.later
            if body.later:
                if not card_setup.ready():
                    _command("--later")
                    state["look"] = None
                    with lock:
                        if going() is None:
                            card_setup.forget_failure()
                return {"status": "later"}
            seen = state["look"]
            if not (seen or body.restart or going()):
                state.update(look=_state(), of=card_setup.looked_at())
                seen = state["look"]
            with lock:
                job = going()
                if hs.card_restart.is_set():
                    return {"status": "restarting"}
                if job:
                    return {"status": "running", "job_id": job.id}
                there = card_setup.ready()
                if body.restart and there:
                    card_setup.hold()
                    wait = hs._restart_notice(app, owner=True, card=True)
                    hs._request_restart(port=getattr(app.state, "instance_port", None),
                                        instance_id=getattr(app.state, "instance_id", None), card=True)
                    return {"status": "restarting", "wait": wait}
                needed = {p["part"] for p in ((seen or {}).get("needed") or {}).get("parts", ())}
                if body.restart or not needed:
                    return {"status": "nothing"}
                if there and needed & {"runtime", "pytorch"} <= set(there):
                    return {"status": "ready"}
                card_setup.release()
                job = jobs.start_cli("setup-card", ["setup-card", "--prepare"],
                                     extra_env={"LOCALM_SETUP_OWNER": owner or ""},
                                     host_label="setup for the graphics card", owner=owner)
                state["job"] = job
                return {"status": "started", "job_id": job.id}
        try:
            return await asyncio.get_running_loop().run_in_executor(get_plugin_executor(), go)
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            logger.warning("the setup for the graphics card was not started", exc_info=True)
            raise HTTPException(503, "localm could not look at the graphics card. Its log says "
                                     "why.") from e
