# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parent-side handle to the ACE-Step v1 worker process.

``V1Runner`` spawns ``_child.worker_main`` in a ``multiprocessing`` "spawn" child, keeps it
(and its loaded model) between jobs, relays progress, and turns a crash, a hang or a cancel
into a Python result. Not thread-safe: callers serialise their own use (``shared.lock``).
"""

from __future__ import annotations

import importlib.util
import multiprocessing as mp
import os
import queue as _queue
import time
from pathlib import Path
from typing import Callable, Optional

from . import V1BudgetRefused, V1Cancelled, V1Error, constants
from .options import SamplerOptions

_POLL_INTERVAL = 0.2
GENERATE_TIMEOUT = 3600.0
CANCEL_GRACE = 15.0

REQUIRED_MODULES = ("torch", "transformers", "diffusers", "tokenizers", "sentencepiece",
                    "safetensors", "scipy", "numpy")
_INSTALL_STEP = ("add PyTorch and the Hugging Face packages first, as docs/gpu-setup.md "
                 "describes under \"HuggingFace Transformers (PyTorch)\"")


def _log():
    from localm.debuglog import logger
    return logger


def _module_present(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def check_dependencies(is_importable: Optional[Callable[[str], bool]] = None) -> None:
    """Raise :class:`V1Error` naming the missing Python packages and how to add them."""
    if is_importable is None:
        is_importable = _module_present
    missing = [m for m in REQUIRED_MODULES if not is_importable(m)]
    if missing:
        raise V1Error(f"ACE-Step v1 music needs the Python package"
                      f"{'s' if len(missing) > 1 else ''} {', '.join(missing)}; {_INSTALL_STEP}")


def check_request(request: dict) -> None:
    """Raise :class:`V1Error` when *request* asks for a length, step count or guidance
    ACE-Step v1 cannot make."""
    duration = float(request["duration"])
    low, high = constants.MIN_DURATION_S, constants.MAX_DURATION_S
    if not low <= duration <= high:
        raise V1Error(f"ACE-Step v1 makes songs from {low:g} to {high:g} seconds; "
                      f"{duration:g} seconds was requested")
    SamplerOptions.from_dict(request.get("options"))


class V1Runner:
    """One isolated ACE-Step v1 worker. ``loaded_key`` names the checkpoint it holds."""

    def __init__(self) -> None:
        self._proc = None
        self._req_q = None
        self._resp_q = None
        self._cancel = None
        self._survivors: list = []

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.is_alive()

    @property
    def pid(self) -> Optional[int]:
        proc = self._proc
        return None if proc is None else proc.pid

    def survivor_pid(self) -> Optional[int]:
        """The process id of an earlier worker that kept running after it was killed, or None."""
        for proc in self._survivors:
            if proc.is_alive():
                return proc.pid
        return None

    def _kill_survivors(self) -> None:
        still = []
        for proc in self._survivors:
            if proc.is_alive():
                try:
                    proc.kill()
                except Exception as e:  # noqa: BLE001
                    _log().warning("ACE-Step v1 worker (pid %s) could not be killed: %s: %s",
                                   proc.pid, type(e).__name__, e)
                proc.join(timeout=5)
            if proc.is_alive():
                still.append(proc)
        self._survivors = still

    def _spawn(self) -> None:
        from localm._mp_spawn import ensure_spawn_uses_venv_python

        from ._child import worker_main
        ensure_spawn_uses_venv_python()
        ctx = mp.get_context("spawn")
        self._req_q = ctx.Queue()
        self._resp_q = ctx.Queue()
        self._cancel = ctx.Event()
        self._proc = ctx.Process(target=worker_main,
                                 args=(self._req_q, self._resp_q, self._cancel, None),
                                 name="localm-acestep-v1-worker", daemon=True)
        self._proc.start()

    def _exit_reason(self) -> str:
        from localm._mp_spawn import describe_exit_code
        return describe_exit_code(None if self._proc is None else self._proc.exitcode)

    def _wait(self, timeout: float, on_event, cancel_check):
        proc, resp_q, cancel = self._proc, self._resp_q, self._cancel
        if proc is None or resp_q is None or cancel is None:
            raise V1Error("The ACE-Step v1 worker is not running.")
        deadline = time.monotonic() + timeout
        cancel_deadline = None
        while True:
            if cancel_check is not None and cancel_deadline is None:
                try:
                    wanted = bool(cancel_check())
                except Exception as e:  # noqa: BLE001
                    _log().warning("ACE-Step v1 cancel check raised %s: %s; the job keeps running",
                                   type(e).__name__, e)
                    wanted = False
                if wanted:
                    cancel.set()
                    cancel_deadline = time.monotonic() + CANCEL_GRACE
            try:
                msg = resp_q.get(timeout=_POLL_INTERVAL)
            except _queue.Empty:
                if not proc.is_alive():
                    reason = self._exit_reason()
                    self._reset()
                    if cancel_deadline is not None:
                        raise V1Cancelled() from None
                    raise V1Error(f"The ACE-Step v1 worker process crashed (exit code {reason}). "
                                  "The server stayed up.") from None
                now = time.monotonic()
                if cancel_deadline is not None and now > cancel_deadline:
                    self.shutdown(grace=0)
                    raise V1Cancelled()
                if now > deadline:
                    self.shutdown(grace=0)
                    raise V1Error(f"The ACE-Step v1 job timed out after {timeout:.0f} s and the "
                                  "worker was stopped.") from None
                continue
            kind = msg[0]
            if kind in ("progress", "log"):
                if on_event is not None:
                    try:
                        on_event(msg)
                    except Exception as e:  # noqa: BLE001
                        _log().warning("ACE-Step v1 progress callback raised %s: %s",
                                       type(e).__name__, e)
                continue
            if cancel_deadline is not None:
                cancel.clear()
                if kind in ("ok", "budget_refused"):
                    raise V1Cancelled()
            if kind == "ok":
                return msg[1]
            if kind == "cancelled":
                raise V1Cancelled()
            if kind == "error":
                raise V1Error(str(msg[1]))
            if kind == "budget_refused":
                raise V1BudgetRefused(str(msg[1]))
            raise V1Error(f"Unexpected reply from the ACE-Step v1 worker: {msg!r}")

    def generate(self, model_path: str, request: dict, out_path: str, *,
                 on_event: Optional[Callable[[tuple], None]] = None,
                 cancel_check: Optional[Callable[[], bool]] = None,
                 device_index: Optional[int] = None,
                 timeout: float = GENERATE_TIMEOUT) -> dict:
        """Generate one song with the checkpoint at *model_path* into the WAV *out_path*.

        *request* carries ``tags``, ``lyrics``, ``duration`` (3 to 240 s), ``seed`` and
        ``options`` (the fields of :class:`SamplerOptions`; unset ones take their defaults). Returns ``{"seconds", "device", "elapsed_s", ...}``. Raises
        :class:`V1Cancelled`, :class:`V1BudgetRefused` or :class:`V1Error`; a failed or
        cancelled job leaves no ``.part`` file beside *out_path* and no new file at it (a file already
        at *out_path* before the job is left as it was)."""
        check_request(request)
        if not os.environ.get("LOCALM_ACESTEP_V1_TEST_MODE"):
            check_dependencies()
        from .engine import estimate_bytes
        needed = estimate_bytes(Path(model_path).stat().st_size) if os.path.exists(model_path) else 0
        payload = dict(request, model_path=str(model_path), out_path=str(out_path),
                       device_index=device_index, needed_bytes=needed)
        existed = os.path.exists(out_path)
        if not self.is_alive():
            self.shutdown(grace=0)
            self._spawn()
        assert self._req_q is not None and self._cancel is not None
        self._cancel.clear()
        self._req_q.put(("generate", payload))
        try:
            return self._wait(timeout, on_event, cancel_check)
        except BaseException:
            for leftover in ((out_path + ".part",) if existed else (out_path, out_path + ".part")):
                try:
                    os.unlink(leftover)
                except OSError:
                    pass
            raise

    def _reset(self) -> None:
        for q in (self._req_q, self._resp_q):
            if q is not None:
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:  # noqa: BLE001
                    pass
        self._proc = None
        self._req_q = None
        self._resp_q = None
        self._cancel = None

    def shutdown(self, grace: float = 5.0) -> bool:
        """Stop the worker (asking first, then killing) and kill again any earlier worker that
        kept running. Process exit releases all of its VRAM. Returns True once no worker
        process of this runner is running."""
        self._kill_survivors()
        proc = self._proc
        if proc is None:
            return not self._survivors
        if proc.is_alive() and grace > 0 and self._req_q is not None:
            try:
                self._req_q.put(("shutdown", None))
            except Exception as e:  # noqa: BLE001
                _log().warning("ACE-Step v1 worker shutdown request failed: %s: %s",
                               type(e).__name__, e)
            proc.join(timeout=grace)
        if proc.is_alive():
            try:
                proc.kill()
            except Exception as e:  # noqa: BLE001
                _log().warning("ACE-Step v1 worker (pid %s) could not be killed: %s: %s",
                               proc.pid, type(e).__name__, e)
            proc.join(timeout=5)
        if proc.is_alive():
            _log().warning("ACE-Step v1 worker (pid %s) kept running after it was killed", proc.pid)
            self._survivors.append(proc)
        self._reset()
        return not self._survivors
