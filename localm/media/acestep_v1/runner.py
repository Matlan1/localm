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
import struct
import time
from pathlib import Path
from typing import Callable, Optional

from . import INSTALL_STEP, V1BudgetRefused, V1Cancelled, V1Error, constants
from .options import SamplerOptions

_POLL_INTERVAL = 0.2
STALL_TIMEOUT = 3600.0
CANCEL_GRACE = 15.0
PROBE_TIMEOUT = 300.0

REQUIRED_MODULES = ("torch", "transformers", "diffusers", "tokenizers", "sentencepiece",
                    "safetensors", "scipy", "numpy", "psutil", "google.protobuf")
_PACKAGE_NAMES = {"google.protobuf": "protobuf"}


def _log():
    from localm.debuglog import logger
    return logger


def _module_present(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def torch_build_has_gpu() -> Optional[bool]:
    """Whether the installed PyTorch was built with CUDA or ROCm, the GPU support this
    engine runs on, read from its ``version.py`` without importing it; None when it is not
    installed or the file cannot be read."""
    import re

    try:
        spec = importlib.util.find_spec("torch")
        origin = None if spec is None else spec.origin
        if origin is None:
            return None
        text = (Path(origin).parent / "version.py").read_text(encoding="utf-8")
    except (ImportError, ValueError, OSError):
        return None
    found = {m.group(1): m.group(2).strip() for m in
             re.finditer(r"^(cuda|hip)\s*(?::[^=]+)?=\s*(.+)$", text, re.MULTILINE)}
    if not found:
        return None
    return any(v not in ("None", "''", '""') for v in found.values())


def check_dependencies(is_importable: Optional[Callable[[str], bool]] = None,
                       lyrics: Optional[str] = None) -> None:
    """Raise :class:`V1Error` naming the missing Python packages and how to add them: the
    engine's own, and with *lyrics* also py3langid (lyrics with words) and pypinyin
    (Chinese lyrics)."""
    if is_importable is None:
        is_importable = _module_present
    missing = [_PACKAGE_NAMES.get(m, m) for m in REQUIRED_MODULES if not is_importable(m)]
    if lyrics and not missing:
        from . import text
        missing = text.optional_modules(lyrics, is_importable)
    if missing:
        raise V1Error(f"ACE-Step v1 music needs the Python package"
                      f"{'s' if len(missing) > 1 else ''} {', '.join(missing)}; {INSTALL_STEP}")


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
    """One isolated ACE-Step v1 worker. ``loaded_key`` names the checkpoint it holds;
    *worker_job* is the picklable callable the worker runs for each job in place of the
    engine. ``card`` is the chosen GPU the running worker is on, None without a choice; ``number``
    its number there where the worker sees other cards too, ``source`` the checkpoint of
    its last finished job, which it still holds."""

    def __init__(self, worker_job: Optional[Callable] = None) -> None:
        self.worker_job = worker_job
        self._crash_trace_path = None
        self._proc = None
        self._req_q = None
        self._resp_q = None
        self._cancel = None
        self._survivors: list = []
        self.card: Optional[int] = None
        # card_use.identity of the card the worker is restricted to, None while it is not.
        self.lies_on: object = None
        self.number: Optional[int] = None
        self.source = None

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
        from localm.bugreport.coredump import worker_crash_trace_path

        from ._child import worker_main
        ensure_spawn_uses_venv_python()
        ctx = mp.get_context("spawn")
        self._req_q = ctx.Queue()
        self._resp_q = ctx.Queue()
        self._cancel = ctx.Event()
        self._crash_trace_path = worker_crash_trace_path("acestep-v1-worker")
        self._proc = ctx.Process(target=worker_main,
                                 args=(self._req_q, self._resp_q, self._cancel,
                                       self._crash_trace_path, self.worker_job),
                                 name="localm-acestep-v1-worker", daemon=True)
        self._proc.start()

    def held(self) -> Optional[tuple]:
        """``(card, bytes)`` of the checkpoint the worker holds on the chosen card, ``bytes`` the size of its files; None without one."""
        from localm.vram import files_bytes
        if self.card is None or self.source is None or not self.is_alive():
            return None
        return self.card, files_bytes(self.source.values() if isinstance(self.source, dict)
                                      else [self.source])

    def _ready(self, choose_card: Optional[Callable], source=None) -> Optional[dict]:
        """Have a worker on the card *choose_card* (``discover.media_card``) names, starting it anew when
        it lies on another one. A chosen card stays for the checkpoint the worker holds; for another
        *source* that one is given back first and the card chosen anew. Returns the variables that show it
        that card alone, None for a worker that has them already or sees every card."""
        if source is not None and self.card is not None and self.source not in (None, source):
            self.shutdown()
        stays = self.is_alive() and (source is None or self.source == source)
        chosen = choose_card("torch", self.card if stays else None) if choose_card else None
        card = chosen.index if chosen else None
        if self.is_alive() and self.card == card:
            return None
        self.shutdown(grace=0)
        self._spawn()
        self.card, self.lies_on = card, None
        if chosen is None:
            return None
        if chosen.env and card is not None:
            from localm import card_use
            self.lies_on = card_use.identity(card)
        self.number = None if chosen.env else chosen.number
        return chosen.env

    def probe(self, timeout: float = PROBE_TIMEOUT, choose_card: Optional[Callable] = None) -> Optional[str]:
        """Ask the worker whether PyTorch sees a GPU: None when it does, else why not. Starts
        the worker when none runs on the chosen card (:meth:`_ready`). Raises :class:`V1Error` when
        it cannot be asked."""
        cards = self._ready(choose_card)
        assert self._req_q is not None and self._cancel is not None
        self._cancel.clear()
        self._req_q.put(("probe", {"cards": cards}))
        return self._wait(timeout, None, None).get("cpu_reason")

    def _exit_reason(self) -> str:
        from localm._mp_spawn import describe_exit_code
        return describe_exit_code(None if self._proc is None else self._proc.exitcode)

    def _wait(self, timeout: float, on_event, cancel_check):
        """Relay the worker's messages until its final reply. *timeout* is how long the worker
        may go without a progress or log message before it is stopped."""
        proc, resp_q, cancel = self._proc, self._resp_q, self._cancel
        if proc is None or resp_q is None or cancel is None:
            raise V1Error("The ACE-Step v1 worker is not running.")
        deadline = time.monotonic() + timeout
        last = "before the first progress report"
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
                    from localm.bugreport.coredump import log_worker_crash
                    log_worker_crash("ACE-Step v1 worker", proc)
                    self._reset()
                    if cancel_deadline is not None:
                        raise V1Cancelled() from None
                    raise V1Error(f"The ACE-Step v1 worker process crashed (exit code {reason}). "
                                  "The server stayed up.") from None
                now = time.monotonic()
                if cancel_deadline is not None and now > cancel_deadline:
                    self.shutdown(grace=0)
                    raise V1Cancelled() from None
                if now > deadline:
                    self.shutdown(grace=0)
                    raise V1Error(f"The ACE-Step v1 job reported no progress for {timeout / 60:.0f} "
                                  f"minutes (last seen {last}) and the worker was stopped. On a slow "
                                  "machine or the CPU a longer song takes more time per step; try a "
                                  "shorter song or fewer steps.") from None
                continue
            kind = msg[0]
            if kind in ("progress", "log"):
                deadline = time.monotonic() + timeout
                if kind == "progress" and isinstance(msg[1], dict):
                    last = f"{msg[1].get('stage')} {msg[1].get('done')} of {msg[1].get('total')}"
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

    def generate(self, model_path, request: dict, out_path: str, *,
                 on_event: Optional[Callable[[tuple], None]] = None,
                 cancel_check: Optional[Callable[[], bool]] = None,
                 choose_card: Optional[Callable] = None,
                 commit_bytes: Optional[int] = None,
                 timeout: float = STALL_TIMEOUT) -> dict:
        """Generate one song with *model_path* (the path of an all-in-one checkpoint, or a part
        set dict, ``parts.PartSet.as_dict``) into the WAV *out_path*.

        *request* carries ``tags``, ``lyrics``, ``duration`` (3 to 240 s), ``seed`` and
        ``options`` (the fields of :class:`SamplerOptions`; unset ones take their defaults).
        *choose_card* names the GPU (:meth:`_ready`); without it the worker takes the first one.
        *commit_bytes* is the memory the machine can still commit now (None when unknown), which
        a run on the CPU is checked against. Returns ``{"seconds", "device", "elapsed_s", ...}``. Raises
        :class:`V1Cancelled`, :class:`V1BudgetRefused` or :class:`V1Error`; a failed or
        cancelled job leaves no ``.part`` file beside *out_path* and no new file at it (a file already
        at *out_path* before the job is left as it was)."""
        check_request(request)
        check_dependencies(lyrics=request.get("lyrics"))
        from .engine import estimate_bytes
        from .parts import source_bytes
        source = dict(model_path) if isinstance(model_path, dict) else str(model_path)
        try:
            needed = estimate_bytes(source_bytes(source))
        except OSError:
            needed = 0
        except (ValueError, KeyError, TypeError, struct.error) as e:
            raise V1Error(f"The checkpoint header cannot be read: {e}") from e
        payload = dict(request, model_path=source, out_path=str(out_path),
                       needed_bytes=needed,
                       commit_bytes=commit_bytes)
        existed = os.path.exists(out_path)
        payload["cards"] = self._ready(choose_card, source)
        payload["device_index"] = self.number
        assert self._req_q is not None and self._cancel is not None
        self._cancel.clear()
        self._req_q.put(("generate", payload))
        try:
            result = self._wait(timeout, on_event, cancel_check)
            self.source = source
            return result
        except BaseException:
            for leftover in ((out_path + ".part",) if existed else (out_path, out_path + ".part")):
                try:
                    os.unlink(leftover)
                except OSError:
                    pass
            raise

    def _reset(self) -> None:
        from localm.debuglog import take_child_crash_trace
        take_child_crash_trace(self._crash_trace_path, "ACE-Step v1 worker")
        self._crash_trace_path = None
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
        self.card = self.number = self.source = self.lies_on = None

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
