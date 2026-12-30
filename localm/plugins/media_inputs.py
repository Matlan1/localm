# SPDX-License-Identifier: AGPL-3.0-or-later
"""The routes that list a media plugin's active ComfyUI workflow inputs for the
media page, and save which of its fields the page shows."""

import hashlib
import importlib
import json

_GENERATORS = {"image": "localm.image_gen.comfy", "music": "localm.music_gen.comfy",
               "video": "localm.video_gen.comfy"}


def make_inputs_router(media: str, prefix: str, backend, host):
    """``GET /api/<prefix>/comfy-inputs`` and ``PUT /api/<prefix>/comfy-inputs/shown``
    for one media plugin, mounted by its register() so they take the plugin's
    scope. Both read the active workflow (or the built-in one) and ComfyUI's node
    list off the event loop."""
    from fastapi import APIRouter, HTTPException, Request
    from pydantic import BaseModel

    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.media.comfy_inputs import describe_inputs
    from localm.media_workflows import read_shown_fields, selected_name, write_shown_fields

    router = APIRouter()

    class _Unreachable(Exception):
        pass

    class ShownRequest(BaseModel):
        keys: list[str]

    def _load(live: bool = True):
        from localm.config import load_config
        from localm.media.comfy_client import comfy_object_info
        gen = importlib.import_module(_GENERATORS[media])
        s = backend.settings(load_config())
        try:
            workflow = json.loads(gen.workflow_path().read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as e:
            raise ValueError(f"The active workflow cannot be read: {e}") from e
        info = comfy_object_info(s["api_url"]) if live and s.get("api_url") else None
        return s, workflow, info, selected_name(media)

    @router.get(f"/api/{prefix}/comfy-inputs")
    async def _comfy_inputs(request: Request, live: bool = True):
        """``live=0`` answers from the workflow file alone, without asking
        ComfyUI (``fields`` None), so a page can show the inputs at once.
        ``revision`` changes when the workflow's content does."""
        owner = bool(host.caller_is_owner(request))

        def _do():
            s, workflow, info, name = _load(live)
            out = describe_inputs(workflow, info,
                                  read_shown_fields(media, name),
                                  owner=owner, media=media)
            text = json.dumps(workflow, sort_keys=True).encode("utf-8", "surrogatepass")
            out.update(workflow=name, revision=hashlib.sha256(text).hexdigest(),
                       reachable=info is not None)
            if owner:
                out["api_url"] = s.get("api_url")
            return out
        try:
            return await run_in_threadpool_bounded(_do, timeout=20.0)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Reading the workflow inputs timed out: {e}") from e

    @router.put(f"/api/{prefix}/comfy-inputs/shown")
    async def _comfy_inputs_shown(body: ShownRequest, request: Request):
        owner = bool(host.caller_is_owner(request))

        def _do():
            _s, workflow, info, name = _load()
            if info is None:
                raise _Unreachable("ComfyUI is not running or does not answer, so the "
                                   "fields cannot be checked; try again once it does.")
            view = describe_inputs(workflow, info, [], owner=owner, media=media)
            valid = {f["key"] for f in view["fields"]}
            unknown = [k for k in body.keys if k not in valid]
            if unknown:
                raise ValueError(f"not a field of this workflow: {unknown[0]}")
            hidden: frozenset = frozenset()
            if not owner:
                hidden = frozenset({f["key"] for f in describe_inputs(
                    workflow, info, [], owner=True, media=media)["fields"]} - valid)
            saved = write_shown_fields(media, name, body.keys, keep=hidden)
            return {"shown": [k for k in saved if k in valid]}
        try:
            return await run_in_threadpool_bounded(_do, timeout=20.0)
        except _Unreachable as e:
            raise HTTPException(503, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Saving the shown fields timed out: {e}") from e

    return router
