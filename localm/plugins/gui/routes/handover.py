# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI hand-over: what only a browser tab holds, kept while the tab loads itself anew.

``POST /api/handover`` keeps the request body and returns ``{"id"}``; ``POST
/api/handover/{id}`` returns it to the same key, as often as asked, until
``DELETE /api/handover/{id}`` or ``KEEP_S`` seconds.

It is held in this process's memory only (``app.state.handover``): nothing is
written to disk, the content is never read or logged, and it ends with the
process. An entry of another key answers like one that is not there (404).
"""

from __future__ import annotations

import asyncio
import secrets
import time

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response

from localm import auth, sessions
from localm.debuglog import logger
from localm.inference.http_server import _require_auth, principal_id

#: How long an entry is kept.
KEEP_S = 300.0
#: The largest body one tab may hand over, in bytes.
MAX_BYTES = 32 * 1024 * 1024
#: How many entries are held at once.
MAX_HELD = 8


def _key_gone(owner) -> bool:
    """True when the key *owner* stands for no longer works. A keystore that could
    not be read answers False."""
    if owner is None or auth.is_owner_identity(owner) or sessions.minted_by_owner_key(owner):
        return False
    return auth.key_hash_live_checked(owner) is False


def _held(app) -> dict:
    """``{id: (principal, body, expires)}`` of the entries still kept."""
    store = getattr(app.state, "handover", None)
    if store is None:
        store = app.state.handover = {}
    now = time.monotonic()
    for ident, (owner, _, expires) in list(store.items()):
        if expires <= now:
            _drop(store, ident, "expired")
        elif _key_gone(owner):
            _drop(store, ident, "its key no longer works")
    return store


def _drop(store: dict, ident: str, why: str) -> None:
    if store.pop(ident, None) is not None:
        logger.debug("handover: an entry was dropped (%s)", why)


async def _body(request: Request) -> bytes:
    """The request body. 413 as soon as it is longer than ``MAX_BYTES``."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "This is too large to hand over.")
    return bytes(data)


def register(app: FastAPI, ctx) -> None:

    def _entry(request: Request, ident: str):
        store = _held(app)
        entry = store.get(ident)
        if entry is None or entry[0] != principal_id(request):
            raise HTTPException(404, "Nothing is held under this id.")
        return store, entry

    @app.post("/api/handover", dependencies=[Depends(_require_auth)])
    async def handover_keep(request: Request):
        """Keep the body for this key and return ``{"id"}``. 413 above ``MAX_BYTES``,
        429 while ``MAX_HELD`` entries are held."""
        owner = principal_id(request)
        data = await _body(request)
        store = _held(app)
        if len(store) >= MAX_HELD:
            raise HTTPException(429, "Too many tabs are handing over at once.")
        ident = secrets.token_urlsafe(24)
        store[ident] = (owner, data, time.monotonic() + KEEP_S)
        asyncio.get_running_loop().call_later(KEEP_S, _drop, store, ident, "expired")
        logger.debug("handover: kept %d bytes", len(data))
        return {"id": ident}

    @app.post("/api/handover/{ident}", dependencies=[Depends(_require_auth)])
    async def handover_take(request: Request, ident: str):
        """The body kept under *ident* by this key; it stays kept. 404 otherwise."""
        _, (_, data, _) = _entry(request, ident)
        logger.debug("handover: %d bytes fetched", len(data))
        return Response(content=data, media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    @app.delete("/api/handover/{ident}", dependencies=[Depends(_require_auth)])
    async def handover_forget(request: Request, ident: str):
        """Forget the entry: the page has everything. 404 when this key holds none."""
        store, _ = _entry(request, ident)
        _drop(store, ident, "fetched")
        return {"gone": True}
