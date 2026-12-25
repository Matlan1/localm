# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a running server does while its llama.cpp runtime is replaced: hold back new replies,
let the running ones finish, unload its models, and load the chat model again afterwards."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from typing import Optional

#: Seconds running replies get before they are stopped.
WAIT_S = 600.0


class Exchange:
    """One replacement of the runtime by a job of this server, for ``JobManager.start_cli``:
    :meth:`ready` when the new build is there, :meth:`after` when the command has ended,
    whatever happened. ``finish_now`` set stops the replies that still run. Events for the
    page have the type ``runtime``."""

    def __init__(self) -> None:
        self.finish_now = threading.Event()
        self._model: Optional[str] = None
        self._held = contextlib.ExitStack()

    def ready(self, job) -> None:
        """Hold back new replies, let the running ones finish and unload the models. Replies
        that run after :data:`WAIT_S`, or once ``finish_now`` is set, are stopped. Raises
        ``JobCancelled`` when *job* is cancelled first."""
        from localm.inference import http_server as hs
        from localm.inference.backends.llamacpp._loader import probe_daemon_held
        active = hs._engines.get(hs._active_model_name or "")
        self._model = hs._active_model_name if active is not None and active.loaded else None

        async def hold() -> None:
            hs._runtime_hold = asyncio.Event()

        async def release() -> None:
            held, hs._runtime_hold = hs._runtime_hold, None
            if held is not None:
                held.set()

        async def answering() -> list:
            busy = {n for n, e in hs._engines.items()
                    if e.loaded and hs._has_requests_in_flight(e)}
            return sorted(busy | set(hs._loads_in_flight))

        def unload(force: bool) -> list:
            left = self._on_loop(hs.unload_all_models(force=force)).get("confirm_required")
            return sorted({*(left or ()), *self._on_loop(answering())})

        self._held.callback(lambda: self._on_loop(release()))
        self._on_loop(hold())
        until = time.time() + WAIT_S
        busy, said = self._on_loop(answering()), None
        while True:
            job.raise_if_cancelled()
            if busy and busy != said:
                said = busy
                job.push({"type": "runtime", "state": "waiting", "models": busy,
                          "until": until})
            force = self.finish_now.is_set() or time.time() >= until
            busy = unload(force)
            if force or not busy:
                break
            self.finish_now.wait(0.5)
        self._held.enter_context(probe_daemon_held())
        job.push({"type": "runtime", "state": "replacing"})

    def after(self, job, ok: bool) -> bool:
        """Let new replies go on and load the chat model that was loaded, unless another one
        became active meanwhile. Returns *ok*: the runtime is the new one even when that model
        does not load with it, which the page is told."""
        from localm.inference import http_server as hs
        self._held.close()
        if self._model and hs._active_model_name in (None, self._model):
            job.push({"type": "runtime", "state": "loading", "model": self._model})
            try:
                self._on_loop(hs.switch_engine(self._model, None, preempt=False))
            except Exception as e:
                from localm.debuglog import logger
                logger.warning("%s did not load after the runtime was replaced: %s",
                               self._model, e)
                job.push({"type": "runtime", "state": "not_loaded", "model": self._model,
                          "error": str(getattr(e, "detail", None) or e)})
        return ok

    @staticmethod
    def _on_loop(work):
        """The result of the coroutine *work*, run on the server's event loop."""
        from localm.inference import http_server as hs
        if hs._server_loop is None:
            return asyncio.run(work)
        return asyncio.run_coroutine_threadsafe(work, hs._server_loop).result()
