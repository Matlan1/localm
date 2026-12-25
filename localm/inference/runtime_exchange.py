# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a running server does while its llama.cpp runtime is replaced: hold back new replies,
let the running ones finish, unload its models, and load the chat model again afterwards."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from typing import Optional

from localm.inference import http_server as hs

#: Seconds running replies get before they are stopped.
WAIT_S = 600.0
#: Seconds another server gets to answer a request to unload.
_ASK_S = 30.0
#: The localm commands that can have a model loaded.
_MODEL_COMMANDS = frozenset({"run", "mcp", "coder", "bench", "serve", "gui"})


class Unwatched:
    """What :class:`Exchange` asks of a job, for a replacement nobody follows as one."""

    def raise_if_cancelled(self) -> None:
        pass

    def push(self, event: dict) -> None:
        from localm.debuglog import logger
        logger.info("runtime replacement: %s", event)


class Exchange:
    """One replacement of the runtime, for ``JobManager.start_cli``: :meth:`ready` when the new
    build is there, :meth:`after` when the command has ended, whatever happened. ``finish_now``
    set stops the replies that still run. Events for the page have the type ``runtime``."""

    def __init__(self) -> None:
        self.finish_now = threading.Event()
        self._model: Optional[str] = None
        self._held = contextlib.ExitStack()

    def ready(self, job) -> None:
        """Return once no model of this installation's servers answers or is loaded. Raises
        ``JobCancelled`` when *job* is cancelled first."""
        from localm.inference.backends.llamacpp._loader import probe_daemon_held
        until = time.time() + WAIT_S
        active = hs._engines.get(hs._active_model_name or "")
        self._model = hs._active_model_name if active is not None and active.loaded else None
        others, programs = self._others()
        if programs:
            job.push({"type": "runtime", "state": "others", "programs": programs})
        self._held.callback(self._release)
        self._on_loop(self._hold())
        said = None

        def waiting(models: list) -> None:
            nonlocal said
            if models and models != said:
                said = models
                job.push({"type": "runtime", "state": "waiting", "models": models, "until": until})

        waiting(self._on_loop(self._answering()))
        while True:
            job.raise_if_cancelled()
            force = self.finish_now.is_set() or time.time() >= until
            busy = self._unload(others, force)
            if force or not busy:
                break
            waiting(busy)
            self.finish_now.wait(0.5)
        self._held.enter_context(probe_daemon_held())
        job.push({"type": "runtime", "state": "replacing"})

    def after(self, job, ok: bool) -> bool:
        """Let new replies go on and load the chat model that was loaded. Returns *ok*: the
        runtime is the new one even when that model does not load with it, which the page is
        told."""
        self._held.close()
        if self._model:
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
        loop = hs._server_loop
        if loop is None:
            return asyncio.run(work)
        return asyncio.run_coroutine_threadsafe(work, loop).result()

    @staticmethod
    async def _hold() -> None:
        hs._runtime_hold = asyncio.Event()

    @staticmethod
    async def _answering() -> list:
        """The models here that answer a request or are being loaded for one."""
        busy = {n for n, e in hs._engines.items() if e.loaded and hs._has_requests_in_flight(e)}
        return sorted(busy | set(hs._loads_in_flight))

    def _release(self) -> None:
        async def free() -> None:
            hold, hs._runtime_hold = hs._runtime_hold, None
            if hold is not None:
                hold.set()
        self._on_loop(free())

    def _unload(self, others: list, force: bool) -> list:
        """Unload what is idle, or with *force* everything, here and in the servers *others*.
        Returns the names of the models that still answer."""
        busy = set(self._on_loop(hs.unload_all_models(force=force)).get("confirm_required") or ())
        busy.update(self._on_loop(self._answering()))
        for server in others:
            busy.update(self._ask(server, force))
        return sorted(busy)

    @staticmethod
    def _others() -> tuple:
        """``(servers, programs)``: the other servers of this data folder
        (``updater_handoff.servers_of``), and the other programs of this installation that can
        have a model loaded and cannot be asked to unload it, as ``localm <command> (pid N)``."""
        from localm import updater, updater_handoff
        try:
            found = updater_handoff.other_processes(updater.repo_root())
            servers = updater_handoff.servers_of(found)
        except OSError as e:
            from localm.debuglog import logger
            logger.warning("could not look for other servers of this installation: %s", e)
            return [], []
        programs = [f"localm {p['purpose']} (pid {p['pid']})" for p in found
                    if p["key"] not in servers and p["purpose"] in _MODEL_COMMANDS]
        return list(servers.values()), programs

    @staticmethod
    def _ask(server: dict, force: bool) -> list:
        """The models that still answer in *server* after it was asked to unload. One that
        cannot be asked has none: its workers are ended when the files are replaced."""
        import requests

        from localm.debuglog import logger
        from localm.selfclient import self_request
        try:
            reply = self_request("POST", "/models/unload", base_url=server["url"], timeout=_ASK_S,
                                 instance_token=server.get("token"),
                                 json={"force": force, "media": False})
            if reply.status_code == 200:
                return list(reply.json().get("confirm_required") or ())
            logger.warning("the server %s did not unload its models (%s)", server["url"],
                           reply.status_code)
        except (requests.RequestException, ValueError) as e:
            logger.warning("the server %s could not be asked to unload its models: %s",
                           server["url"], e)
        return []
