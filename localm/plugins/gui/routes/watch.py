# SPDX-License-Identifier: AGPL-3.0-or-later
"""GET /api/watch: everything one window of the page follows, on one connection.

``s`` names a source and may stand up to MAX_SOURCES times: ``live``,
``coder:ID:N``, ``coder:ID:replay`` or ``job:ID:N``, where N is the number of the
newest event the page has. Each source is the event stream of that name, asked
through the whole app as a request of its own with this request's headers, so
what the caller may see is decided there and nowhere else. Its frames come with a
line ``event: I`` before them, I being its place in the query, from 0; the first is
``{"type": "started"}``, the last ``{"type": "ended", "status": S}``.

With ``hold=0`` the response brings what is new without keeping the connection: once
every source has answered, and sent the history it was asked for, it ends after
QUIET_S seconds without a frame or LOOK_S seconds in all; before that, after ten
times LOOK_S.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Annotated
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, HTTPException, Query, Request

import localm.plugins.gui.web as _web
from localm.inference.http_server import _require_auth
from localm.streaming_response import StreamingResponse

MAX_SOURCES = 256
QUIET_S = 0.1
LOOK_S = 1.0
_SOURCE = re.compile(r"live|(coder|job):([A-Za-z0-9_-]{1,64}):([0-9]{1,15}|replay)")
# What an inner request keeps of the outer one's scope. The answers kept there
# for the outer request, its sign-in above all, are not among them.
_KEPT = ("type", "asgi", "http_version", "method", "scheme", "root_path", "client", "server", "headers")


def _target(source: str) -> tuple[str, dict]:
    """``(path, query)`` of *source*. Raises HTTPException 400."""
    m = _SOURCE.fullmatch(source)
    if not m or (m[1] == "job" and m[3] == "replay"):
        raise HTTPException(400, "Unknown source")
    if not m[1]:
        return "/api/live", {}
    path = f"/api/coder/sessions/{m[2]}/events" if m[1] == "coder" else f"/api/jobs/{m[2]}/events"
    return path, {"replay": "true"} if m[3] == "replay" else {"after": m[3]}


async def _follow(request: Request, number: int, path: str, query: dict,
                  out: asyncio.Queue, gone: asyncio.Event, owing: set[int]) -> None:
    """Run GET *path* through the app and put its frames on *out*, until it ends
    or *gone* is set. *number* is in *owing* until the source has answered, and
    while a history of it is under way."""
    scope = {k: request.scope[k] for k in _KEPT if k in request.scope}
    scope.update(path=path, raw_path=path.encode(), query_string=urlencode(query).encode(), state={})
    label = f"event: {number}\n".encode()
    sent, status, rest = False, 500, b""

    async def say(**event) -> None:
        await out.put(label + f"data: {json.dumps(event)}\n\n".encode())

    async def receive() -> dict:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status, rest
        if message["type"] == "http.response.start":
            status = message["status"]
            if status == 200:
                await say(type="started")
                if "replay" not in query:
                    owing.discard(number)
        elif status == 200:
            *frames, rest = (rest + message.get("body", b"")).split(b"\n\n")
            for frame in frames:
                if frame.startswith(b"data: "):
                    await out.put(label + frame + b"\n\n")
                if frame.startswith(b'data: {"type": "reset"'):
                    owing.add(number)
                elif frame.startswith(b'data: {"type": "replay_done"'):
                    owing.discard(number)

    try:
        await request.app(scope, receive, send)
    finally:
        owing.discard(number)
        if not gone.is_set():
            await say(type="ended", status=status)
            await out.put(None)


def register(app: FastAPI, ctx) -> None:
    @app.get("/api/watch", dependencies=[Depends(_require_auth)])
    async def watch(request: Request, s: Annotated[list[str], Query(max_length=MAX_SOURCES)], hold: bool = True):
        """Everything one window of the page follows, on one connection."""
        targets = [_target(source) for source in s]

        async def _stream():
            out: asyncio.Queue = asyncio.Queue(maxsize=16)
            gone = asyncio.Event()
            owing = set(range(len(targets)))
            tasks = [asyncio.create_task(_follow(request, i, *t, out, gone, owing)) for i, t in enumerate(targets)]
            following = len(tasks)
            clock = asyncio.get_running_loop().time
            over = latest = clock() + 10 * LOOK_S
            try:
                while following and (hold or clock() < over):
                    if owing:
                        over = latest
                    elif over == latest:
                        over = clock() + LOOK_S
                    try:
                        frame = await asyncio.wait_for(
                            out.get(), _web._KEEPALIVE_S if hold else LOOK_S if owing else QUIET_S)
                    except TimeoutError:
                        if not hold and owing:
                            continue
                        if not hold:
                            return
                        frame = b": keepalive\n\n"
                    if frame is None:
                        following -= 1
                    else:
                        yield frame
            finally:
                gone.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        return StreamingResponse(_stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
