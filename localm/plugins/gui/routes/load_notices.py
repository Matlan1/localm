# SPDX-License-Identifier: AGPL-3.0-or-later
"""GET /api/load-notices: the model loads that failed or were refused.

The body is ``{"notices": [{model, code, reason, detail, fix, at, stale, owner, previous, problem}]}``. The same
list is pushed as ``{"type": "load_notices", "notices": [...]}`` on ``/api/live``.
``reason`` and ``detail`` are path-scrubbed for a caller other than the local operator; ``owner`` says
whether the caller may change the setting a ``fix`` names; ``stale`` marks a notice whose
load settings or model files changed since it was recorded; ``previous`` names the model
the failed switch unloaded, when it is not loaded now (only for a ``kind`` "chat" notice).
A ``kind`` "start" notice shows while the ``start_model`` setting names its model; ``problem`` says
why that one cannot load ("removed", "file" or "kind").
``POST /api/load-notices/dismiss`` with ``{"model": ...}`` forgets one notice.
"""

from __future__ import annotations

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel

from localm import scopes
from localm.executor import get_plugin_executor
from localm.inference import http_server as hs
from localm.inference import load_notices
from localm.inference.routing_latch import load_fingerprint
from localm.model_manager import get_model_info


class _Dismiss(BaseModel):
    model: str


def notices_for(request: Request) -> list[dict]:
    """The notices that still apply, as *request*'s caller may see them. Blocking:
    reads the load fingerprint of each notice's model; run it off the event loop."""
    if not hs.caller_grants(request, scopes.MODELS_READ):
        return []
    owner = hs.caller_is_operator(request)
    from localm.inference.embedder import _current_spec
    embedding_model = _current_spec()
    show = hs.path_formatter(request)
    previous = hs._last_active_model_name
    previous_gone = bool(previous) and not hs._is_reusable(hs._engines.get(previous))
    from localm.config import load_config
    from localm.model_manager.start_model import chosen
    start_model = chosen(load_config())
    out = []
    for notice in load_notices.snapshot(load_fingerprint):
        if notice.stale and get_model_info(notice.model) is None:
            continue
        if notice.kind == "embedder" and notice.model != embedding_model:
            continue
        if notice.kind == "start" and notice.model != start_model:
            continue
        item = notice.as_dict()
        item["reason"] = show(item["reason"])
        item["detail"] = show(item["detail"]) if item["detail"] else ""
        item["model"] = show(item["model"])
        item["owner"] = owner
        shown_previous = (previous if previous_gone and previous != notice.model
                          and notice.kind == "chat" else None)
        item["previous"] = show(shown_previous) if shown_previous else None
        out.append(item)
    return out


def register(app: FastAPI, ctx) -> None:
    @app.get("/api/load-notices", dependencies=[Depends(hs.require_scope(scopes.MODELS_READ))])
    async def gui_load_notices(request: Request):
        """The model loads that failed or were refused, newest first."""
        import asyncio
        loop = asyncio.get_running_loop()
        notices = await loop.run_in_executor(get_plugin_executor(), notices_for, request)
        return {"notices": notices}

    @app.post("/api/load-notices/dismiss", dependencies=[Depends(hs.require_scope(scopes.MODELS_WRITE))])
    async def gui_dismiss_load_notice(request: Request, body: _Dismiss):
        """Forget the notice of one model, for every open page. *model* is the name the
        list showed, which for a caller without the host paths is the scrubbed name."""
        show = hs.path_formatter(request)
        shown = [m for m in load_notices.models() if body.model in (m, show(m))]
        return {"dismissed": any([load_notices.clear(m) for m in shown])}
