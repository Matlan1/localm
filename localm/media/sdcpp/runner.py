# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parent-side handle to the stable-diffusion.cpp worker process.

``SdRunner`` spawns ``_child.worker_main`` in a ``multiprocessing`` "spawn"
child, keeps it (and its loaded model) between requests, relays progress, and
turns a crash, a hang or a cancel into a Python result. A native abort kills
only the child. Not thread-safe: callers serialise their own use.
"""

from __future__ import annotations

import multiprocessing as mp
import queue as _queue
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from localm.media import held

_POLL_INTERVAL = 0.2

PROBE_TIMEOUT = 120.0
LOAD_TIMEOUT = 1800.0
GENERATE_TIMEOUT = 7200.0

# How long a cancelled generation may take to stop before the worker is killed.
CANCEL_GRACE = 15.0
STOPPING_GRACE = 3.0   # the same while localm is stopping


class SdCancelled(Exception):
    """The generation was cancelled."""


class SdWorkerError(RuntimeError):
    """The worker reported a failure, crashed or timed out."""


class SdBudgetRefused(SdWorkerError):
    """The runtime refused a generation because a graph segment did not fit
    the ``max_vram`` budget the model was loaded with."""


EventCallback = Callable[[tuple], None]


def _ctx_model_name(ctx: dict) -> str:
    """The file name of the main model in the sd.cpp context *ctx*: its
    ``model_path`` or else its ``diffusion_model_path``."""
    return Path(str(ctx.get("model_path") or ctx.get("diffusion_model_path") or "?")).name


class SdRunner:
    """One isolated sd.cpp worker. ``loaded_key`` names the model set it holds,
    ``loaded_ctx`` is the context fields it was loaded with and ``card`` the GPU the person
    chose that it runs on, None for the runtime's own choice."""

    def __init__(self) -> None:
        self._proc = None
        self._req_q = None
        self._resp_q = None
        self._cancel = None
        self._crash_trace_path = None
        self._survivors: list = []
        self.loaded_key: Optional[Any] = None
        self.load_info: Optional[dict] = None
        self.loaded_ctx: Optional[dict] = None
        self.card: Optional[int] = None
        # card_use.identity of the card the worker is restricted to, None while it is not.
        self.lies_on: object = None
        self._on: Optional[tuple] = None
        self._next: Optional[Any] = None
        self._attention_rate: Optional[dict] = None

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.is_alive()

    def survivor_pid(self) -> Optional[int]:
        """The process id of an earlier worker that kept running after it was
        killed, while it still runs, or None. Changes nothing."""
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
                except Exception:
                    pass
                proc.join(timeout=5)
            if proc.is_alive():
                still.append(proc)
        self._survivors = still

    @property
    def pid(self) -> Optional[int]:
        proc = self._proc
        return None if proc is None else proc.pid

    def _chosen(self, runtime_dir):
        """The ``discover.MediaCard`` for the runtime in *runtime_dir*, with the ``env`` that shows
        it alone. A worker running that runtime stays on its card while it is one of the chosen ones."""
        from localm.discover import media_card
        from .runtime import card_engine
        folder = Path(runtime_dir)
        maker = folder.name.rpartition("-")[2]
        same = self._on is not None and self._on[0] == folder and self.is_alive()
        chosen = media_card(maker, self.card if same else None, engine=card_engine(folder))
        if maker == "vulkan" and chosen.index is not None and not chosen.kept:
            from localm.media.vulkan_cards import environment
            return replace(chosen, env=environment(chosen))
        return chosen

    def stop_for_reload(self) -> None:
        """Stop the worker; the next :meth:`ensure_loaded` starts one on the same card."""
        on = self._on
        self.shutdown()
        self._next = on[1] if on is not None else None

    def _start_on(self, runtime_dir, chosen) -> None:
        """A fresh worker for *chosen* (:meth:`_chosen`), in place of the one that runs."""
        lies_on = self.lies_on if chosen.kept and self._on is not None else None
        if chosen.kept and self._on is not None:
            chosen = self._on[1]
        elif chosen.env and chosen.index is not None:
            from localm import card_use
            lies_on = card_use.identity(chosen.index)
        self.shutdown()
        self._spawn()
        self._on, self.card, self.lies_on = (Path(runtime_dir), chosen), chosen.index, lies_on

    def held(self) -> Optional[tuple]:
        """``(card, bytes)`` of the model the worker holds on the chosen card, ``bytes`` the size of its
        files, at most its ``max_vram`` budget when that is one figure; None without one."""
        from localm.vram import files_bytes
        if self.card is None or self.loaded_ctx is None or not self.is_alive():
            return None
        size = files_bytes(self.loaded_ctx.values())
        try:
            size = min(size, int(float(self.loaded_ctx["max_vram"]) * 1024 ** 3))
        except (KeyError, TypeError, ValueError):
            pass    # no budget, or one for each of several devices
        return self.card, size

    def choose(self, runtime_dir):
        """Stop the worker and choose the card of the next :meth:`ensure_loaded` with the runtime in
        *runtime_dir*, so the caller can size that load for it. Returns the ``discover.MediaCard``."""
        self.shutdown()
        self._next = self._chosen(runtime_dir)
        return self._next

    def _spawn(self) -> None:
        from localm._mp_spawn import ensure_spawn_uses_venv_python
        from ._child import worker_main
        ensure_spawn_uses_venv_python()
        ctx = mp.get_context("spawn")
        self._req_q = ctx.Queue()
        self._resp_q = ctx.Queue()
        self._cancel = ctx.Event()
        self._crash_trace_path = None
        from localm.audit import diagnostics_allowed
        if diagnostics_allowed():
            from localm.debuglog import child_crash_trace_path, logger
            try:
                self._crash_trace_path = child_crash_trace_path("sdcpp-worker")
            except OSError as e:
                logger.warning("could not allocate a native-fault trace file (%s); a "
                               "native fault in the media worker will not be traced", e)
        self._proc = ctx.Process(
            target=worker_main,
            args=(self._req_q, self._resp_q, self._cancel, self._crash_trace_path),
            name="localm-sdcpp-worker", daemon=True)
        self._proc.start()

    def _exit_reason(self) -> str:
        from localm._mp_spawn import describe_exit_code
        return describe_exit_code(None if self._proc is None else self._proc.exitcode)

    def _crash_detail(self) -> str:
        from localm.bugreport.coredump import log_worker_crash
        log_worker_crash("sd.cpp worker", self._proc)
        return self._native_trace_detail() + self._native_output_detail()

    def _native_output_detail(self) -> str:
        """The native output the worker captured while it loaded the library
        (``_child._off_the_console``), when the worker died before it could
        report it; "" when there is none. The file is removed."""
        from ._child import native_output_path
        native = native_output_path(self._crash_trace_path)
        if native is None:
            return ""
        p = Path(native)
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""
        finally:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        if not text:
            return ""
        from localm.debuglog import logger
        logger.error("sd.cpp worker native output before it stopped:\n%s", text)
        return f" Native output: {text.splitlines()[-1].strip()}."

    def _native_trace_detail(self) -> str:
        path = self._crash_trace_path
        if path is None:
            return " No native stack trace was captured."
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = ""
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if not text:
            return " No native stack trace was captured."
        from localm.debuglog import logger
        logger.error("sd.cpp worker native fault trace:\n%s", text)
        return f" Native fault: {text.splitlines()[0].strip()}."

    def _wait(self, label: str, timeout: float, *,
              on_event: Optional[EventCallback] = None,
              cancel_check: Optional[Callable[[], bool]] = None):
        """The final reply to the command in flight, relaying events to
        *on_event*. Raises :class:`SdCancelled` or :class:`SdWorkerError`."""
        proc, resp_q, cancel = self._proc, self._resp_q, self._cancel
        if proc is None or resp_q is None or cancel is None:
            raise SdWorkerError("The media worker is not running.")
        deadline = time.monotonic() + timeout
        cancel_deadline = None
        while True:
            if cancel_check is not None and cancel_deadline is None:
                try:
                    wanted = bool(cancel_check())
                except Exception:
                    wanted = False
                if wanted:
                    cancel.set()
                    cancel_deadline = time.monotonic() + CANCEL_GRACE
            if cancel_deadline is not None and held.CLOSING.is_set():
                cancel_deadline = min(cancel_deadline, time.monotonic() + STOPPING_GRACE)
            try:
                msg = resp_q.get(timeout=_POLL_INTERVAL)
            except _queue.Empty:
                if not proc.is_alive():
                    reason = self._exit_reason()
                    detail = self._crash_detail()
                    self._reset()
                    if cancel_deadline is not None:
                        raise SdCancelled("Generation cancelled.") from None
                    raise SdWorkerError(
                        f"The media worker process crashed (exit code {reason}) during "
                        f"'{label}'. The server stayed up.{detail}") from None
                now = time.monotonic()
                if cancel_deadline is not None and now > cancel_deadline:
                    self.shutdown(grace=0)
                    raise SdCancelled(
                        "Generation cancelled (the media worker was stopped).") from None
                if now > deadline:
                    self.shutdown(grace=0)
                    raise SdWorkerError(
                        f"The media worker '{label}' timed out after {timeout:.0f}s and "
                        "was stopped. The server stayed up.") from None
                continue
            kind = msg[0]
            if kind in ("progress", "log", "preview"):
                if on_event is not None:
                    try:
                        on_event(msg)
                    except Exception:
                        pass
                continue
            if cancel_deadline is not None:
                cancel.clear()
                if kind in ("ok", "budget_refused"):
                    raise SdCancelled("Generation cancelled.")
            if kind == "ok":
                return msg[1]
            if kind == "cancelled":
                raise SdCancelled(msg[1] or "Generation cancelled.")
            if kind == "error":
                raise SdWorkerError(str(msg[1]))
            if kind == "budget_refused":
                raise SdBudgetRefused(str(msg[1]))
            raise SdWorkerError(f"Unexpected reply from the media worker: {msg!r}")

    def _request(self, name: str, payload, timeout: float, **kw):
        if self._req_q is None or self._cancel is None or not self.is_alive():
            raise SdWorkerError("The media worker is not running.")
        self._cancel.clear()
        self._req_q.put((name, payload))
        return self._wait(name, timeout, **kw)

    def probe(self, runtime_dir, extra_dirs=None, timeout: float = PROBE_TIMEOUT) -> dict:
        """Load the runtime in a fresh worker, check its ABI and list its
        devices, then stop the worker. Raises :class:`SdWorkerError`."""
        self.shutdown(grace=0)
        self._spawn()
        try:
            return self._request("probe", {"runtime_dir": str(runtime_dir),
                                           "extra_dirs": [str(d) for d in extra_dirs or []]},
                                 timeout)
        finally:
            self.shutdown()

    def ensure_loaded(self, key, runtime_dir, ctx: dict, *, extra_dirs=None,
                      timeout: float = LOAD_TIMEOUT,
                      on_event: Optional[EventCallback] = None,
                      cancel_check: Optional[Callable[[], bool]] = None) -> dict:
        """Hold the model set *ctx* (identified by *key*) in a live worker on the
        chosen card (:meth:`_chosen`), spawning or replacing the worker when it holds
        something else or lies on another card. A worker replaced here stays on its card while that
        is a chosen one; :meth:`choose` picks anew.
        Returns the load info (model version, capabilities, devices)."""
        chosen, self._next = self._next or self._chosen(runtime_dir), None
        if (self.is_alive() and self.loaded_key == key and self.load_info is not None
                and self.card == chosen.index):
            return self.load_info
        self._start_on(runtime_dir, chosen)
        assert self._on is not None
        try:
            info = self._request("load", {"runtime_dir": str(runtime_dir),
                                          "extra_dirs": [str(d) for d in extra_dirs or []],
                                          "cards": self._on[1].env, "ctx": ctx},
                                 timeout, on_event=on_event, cancel_check=cancel_check)
        except BaseException:
            self.shutdown(grace=0)
            raise
        self.loaded_key = key
        self.load_info = info
        self.loaded_ctx = dict(ctx)
        from localm.debuglog import logger
        logger.info("sd.cpp model ready: %s", _ctx_model_name(ctx))
        return info

    def attention_rate(self, runtime_dir, head_dim: int = 128,
                       timeout: float = PROBE_TIMEOUT,
                       devices: Optional[list] = None) -> Optional[float]:
        """The loaded worker's flash attention throughput at head size
        *head_dim* on ggml *devices* (names; the worker's default device when
        empty) (``_child`` ``attention_rate``), in floating point operations
        per second, measured once per worker, head size and devices. None when
        it could not be measured. Raises :class:`SdWorkerError` when no worker
        is running or the probe fails."""
        if self._attention_rate is None:
            self._attention_rate = {}
        names = tuple(str(n) for n in devices or ())
        key = (int(head_dim), names)
        if key not in self._attention_rate:
            payload: dict = {"runtime_dir": str(runtime_dir), "head_dim": int(head_dim)}
            if names:
                payload["devices"] = list(names)
            self._attention_rate[key] = self._request("attention_rate", payload, timeout)
        return self._attention_rate[key]

    def generate_image(self, params: dict, *, timeout: float = GENERATE_TIMEOUT,
                       on_event: Optional[EventCallback] = None,
                       cancel_check: Optional[Callable[[], bool]] = None) -> dict:
        """Generate one image with the loaded model. Returns ``{"width",
        "height", "channel", "data", "seed"}``; raises :class:`SdCancelled` or
        :class:`SdWorkerError` (:class:`SdBudgetRefused` when the load's
        ``max_vram`` budget was too small). The load facts the library's
        build log reported during the generation (``"facts"``) replace those in
        :attr:`load_info` (:meth:`_take_facts`)."""
        return self._take_facts(self._request("generate_image", params, timeout,
                                              on_event=on_event, cancel_check=cancel_check))

    def upscale_image(self, params: dict, runtime_dir, extra_dirs=None, *,
                      timeout: float = GENERATE_TIMEOUT,
                      on_event: Optional[EventCallback] = None,
                      cancel_check: Optional[Callable[[], bool]] = None) -> dict:
        """Upscale one image with an ESRGAN model (*params*: ``model_path``,
        ``image`` as ``{"width", "height", "channel", "data"}``, optional
        ``tile_size``). Starts a worker holding no diffusion model when none is
        running on the chosen card (:meth:`_chosen`). Returns ``{"width", "height", "channel", "data", "scale"}``;
        raises :class:`SdCancelled` or :class:`SdWorkerError`."""
        chosen = self._chosen(runtime_dir)
        if not self.is_alive() or self.card != chosen.index:
            self._start_on(runtime_dir, chosen)
        payload = dict(params, runtime_dir=str(runtime_dir), cards=chosen.env,
                       extra_dirs=[str(d) for d in extra_dirs or []])
        result = self._request("upscale_image", payload, timeout,
                               on_event=on_event, cancel_check=cancel_check)
        from localm.debuglog import logger
        logger.info("sd.cpp upscaler ready: %s", Path(str(params.get("model_path") or "?")).name)
        return result

    def generate_video(self, params: dict, *, timeout: float = GENERATE_TIMEOUT,
                       on_event: Optional[EventCallback] = None,
                       cancel_check: Optional[Callable[[], bool]] = None) -> dict:
        """Generate one clip with the loaded model. Returns ``{"width",
        "height", "channel", "frames", "fps", "audio", "seed"}`` (``frames`` a
        list of raw pixel buffers; ``audio`` None or interleaved float32 samples
        with ``sample_rate``, ``channels`` and ``sample_count``); raises
        :class:`SdCancelled` or :class:`SdWorkerError` (:class:`SdBudgetRefused`
        when the load's ``max_vram`` budget was too small). The reply's load
        facts update :attr:`load_info` as for :meth:`generate_image`."""
        return self._take_facts(self._request("generate_video", params, timeout,
                                              on_event=on_event, cancel_check=cancel_check))

    def _take_facts(self, result: dict) -> dict:
        """*result* without its ``"facts"``, which replace the matching keys of
        :attr:`load_info` where the library reported a value."""
        facts = result.pop("facts", None) if isinstance(result, dict) else None
        if facts and self.load_info is not None:
            self.load_info = {**self.load_info,
                              **{k: v for k, v in facts.items() if v not in (None, "")}}
        return result

    def _reset(self) -> None:
        for q in (self._req_q, self._resp_q):
            if q is not None:
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:
                    pass
        self._proc = None
        self._req_q = None
        self._resp_q = None
        self._cancel = None
        self.loaded_key = None
        self.load_info = None
        self.loaded_ctx = None
        self.card = self.lies_on = None
        self._on = None
        self._attention_rate = None

    def shutdown(self, grace: float = 5.0) -> bool:
        """Stop the worker (asking first, then killing), and kill again any
        earlier worker that kept running after its kill. Process exit releases
        all of its VRAM. Safe to call repeatedly. Returns True once no worker
        process of this runner is running; False when one kept running after
        the kill: it is logged at WARNING, its process id stays readable through
        :meth:`survivor_pid`, and the next call kills it again. The runner is
        reset either way, so the next job starts a fresh worker."""
        self._kill_survivors()
        proc = self._proc
        if proc is None:
            return not self._survivors
        if proc.is_alive() and grace > 0 and self._req_q is not None:
            try:
                self._req_q.put(("shutdown", None))
            except Exception:
                pass
            proc.join(timeout=grace)
        if proc.is_alive():
            try:
                proc.kill()
            except Exception:
                pass
            proc.join(timeout=5)
        if self._crash_trace_path is not None:
            try:
                self._crash_trace_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._crash_trace_path = None
        if proc.is_alive():
            from localm.debuglog import logger
            logger.warning("sd.cpp worker (pid %s) kept running after it was killed", proc.pid)
            self._survivors.append(proc)
        self._reset()
        return not self._survivors
