# SPDX-License-Identifier: AGPL-3.0-or-later
"""The managed KoboldCpp music server: one process per model set, resident
between jobs, bound to 127.0.0.1 with a fresh random API key per start.

Every public function here is serialised by one module lock, so two music jobs
never share or race the process; a job that arrives while another runs waits
for it. The server exits on :func:`stop` (the chat/media VRAM handover), after
:data:`IDLE_SECONDS` without a job, when a job needs a different model set or
backend, and with localm (see ``_proc``).

Progress comes from localm's own phase lines and a heartbeat while a request
runs: KoboldCpp's native output is block-buffered on a pipe, so it arrives too
late to report stages from. That output is kept in memory only, for the reason
shown when the process fails.
"""

from __future__ import annotations

import atexit
import collections
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import _proc
from .runtime import Runtime

IDLE_SECONDS = 600.0
START_TIMEOUT = 900.0
HEARTBEAT_SECONDS = 15.0
# How long a dropped connection waits for the process to exit before the
# failure is reported as a request error rather than the process stopping.
_EXIT_GRACE = 3.0
_POLL = 0.25
_LOG_LINES = 200

Progress = Callable[[str], None]
CancelCheck = Callable[[], bool]


class ServerError(RuntimeError):
    """The server could not start, or a request to it failed."""


class StartError(ServerError):
    """The server did not start or did not load the music models. ``crashed`` is
    True when the process exited while loading for a reason other than running
    out of memory."""

    def __init__(self, message: str, *, crashed: bool = False) -> None:
        super().__init__(message)
        self.crashed = crashed


_MEMORY_RE = re.compile(
    r"out of memory|outofmemory|\boom\b|failed to allocate|cudamalloc|vk_error_out_of"
    r"|insufficient memory", re.IGNORECASE)


def _mentions_memory(text: str) -> bool:
    return _MEMORY_RE.search(text) is not None


class Cancelled(Exception):
    """The job was cancelled; the server was stopped to end it."""


@dataclass(frozen=True)
class ModelSet:
    """The ACE-Step component files. ``lm`` is optional: without it the DiT
    generates from the caption and lyrics alone."""
    text_encoder: str
    dit: str
    vae: str
    lm: Optional[str] = None


@dataclass(frozen=True)
class ServerKey:
    """Everything a running server was started with; a job whose key differs
    gets a fresh server. ``card`` is the GPU the person chose (``discover.media_card``), ``env``
    shows the server that card alone (not compared), ``device`` the GPU id on its command line."""
    launcher: str
    backend: str
    models: ModelSet
    lowvram: bool = False
    device: Optional[int] = None
    card: Optional[int] = None
    env: Optional[dict] = field(default=None, compare=False)
    # card_use.identity of the card the server is restricted to, None while it is not.
    lies_on: object = field(default=None, compare=False)


def _restricted_to(card: Optional[int], device: Optional[int], env: Optional[dict]) -> object:
    """``card_use.identity`` of *card* when the server is started on it alone (by *env* or by
    *device*), else None."""
    if card is None or not (env or device is not None):
        return None
    from localm import card_use
    return card_use.identity(card)


def lies_on() -> object:
    """:class:`ServerKey` ``lies_on`` of the running server, None without one."""
    srv = _server
    return srv.key.lies_on if srv is not None and srv.alive() else None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# GPU ids KoboldCpp's --usecuda accepts.
CUDA_DEVICE_IDS = range(4)


def pci_order_index(index: int, gpus: list) -> Optional[int]:
    """The position of ``list_gpus`` device *index* when the devices in *gpus*
    (``discover.list_gpus`` entries) are ordered by PCI bus, the CUDA device
    order KoboldCpp sets (``CUDA_DEVICE_ORDER=PCI_BUS_ID``) before it reads
    ``--usecuda <id>``. None when *index* is not in *gpus* or a device has no
    PCI bus or shares one with another."""
    from localm.linux_gpus import NUMBERING
    if any(g.get("numbering") == NUMBERING for g in gpus):
        return None
    buses = [g.get("pci_bus_id") for g in gpus]
    if not all(isinstance(b, int) and not isinstance(b, bool) for b in buses):
        return None
    if len(set(buses)) != len(buses):
        return None
    for g in gpus:
        if g.get("index") == index:
            return sorted(buses).index(g["pci_bus_id"])
    return None


def running_on(backend: str) -> tuple:
    """``(card, device, env)`` of the running server of *backend* (:class:`ServerKey`), all None
    when none runs."""
    srv = _server
    if srv is None or srv.key.backend != backend or not srv.alive():
        return None, None, None
    return srv.key.card, srv.key.device, srv.key.env


def held() -> Optional[tuple]:
    """``(card, bytes)`` of the models the running server holds on the chosen card, ``bytes`` the
    size of their files; None without one."""
    from localm.vram import files_bytes
    srv = _server
    if srv is None or srv.key.card is None or not srv.alive():
        return None
    models = srv.key.models
    return srv.key.card, files_bytes([models.text_encoder, models.dit, models.vae, models.lm])


def device_for(backend: str, main_gpu_index,
               gpus: Optional[Callable[[], list]] = None) -> Optional[int]:
    """The GPU id to start KoboldCpp's *backend* on for the chosen card
    *main_gpu_index*, or None for KoboldCpp's own choice: None for the cpu
    backend, an unset or invalid index, and a CUDA index KoboldCpp cannot take
    (it accepts 0 to 3).

    ``main_gpu_index`` counts devices as ``discover.list_gpus`` does (the CUDA
    runtime's order). For the cuda backend it is turned into KoboldCpp's PCI
    bus order with :func:`pci_order_index` over the devices *gpus* returns
    (``discover.list_gpus``; called only then). Without *gpus* the index is
    passed as it is, logged at DEBUG; when the order cannot be told and more
    than one GPU is listed, it is passed as it is and a WARNING says so. The
    vulkan backend takes the index as it is."""
    if backend not in ("cuda", "vulkan") or isinstance(main_gpu_index, bool):
        return None
    if not isinstance(main_gpu_index, int) or main_gpu_index < 0:
        return None
    if backend == "cuda":
        from localm.debuglog import logger
        listed: list = []
        if gpus is None:
            logger.debug("koboldcpp music: no GPU list given; main GPU %d is passed "
                         "to KoboldCpp as it is", main_gpu_index)
        else:
            listed = gpus()
        mapped = pci_order_index(main_gpu_index, listed)
        if mapped is None and len(listed) > 1:
            logger.warning("koboldcpp music: the PCI order of the %d GPUs is not known, so "
                           "main GPU %d is passed to KoboldCpp as it is and may name "
                           "another GPU there", len(listed), main_gpu_index)
        elif mapped is not None and mapped != main_gpu_index:
            logger.info("koboldcpp music: main GPU %d is GPU %d in KoboldCpp's PCI order",
                        main_gpu_index, mapped)
        index = main_gpu_index if mapped is None else mapped
        if index not in CUDA_DEVICE_IDS:
            logger.warning("koboldcpp music: main GPU %d is past the GPUs KoboldCpp's CUDA "
                           "build can be pointed at (0 to 3); it picks its own", index)
            return None
        return index
    return main_gpu_index


def build_argv(key: ServerKey, port: int) -> list:
    """The launcher command line for *key*: music models only, loopback. The API
    key is passed in the ``KCPP_PASSWORD`` environment variable, not here.
    ``key.device`` names the one GPU of the cuda or vulkan backend
    (``--usecuda <id>`` / ``--usevulkan <id>``); without it KoboldCpp picks."""
    m = key.models
    argv = [key.launcher,
            "--musicembeddings", m.text_encoder,
            "--musicdiffusion", m.dit,
            "--musicvae", m.vae]
    if m.lm:
        argv += ["--musicllm", m.lm]
    argv += ["--host", "127.0.0.1", "--port", str(port), "--skiplauncher", "--quiet"]
    if key.lowvram:
        argv.append("--musiclowvram")
    device = [] if key.device is None else [str(key.device)]
    if key.backend == "cuda":
        argv += ["--usecuda"] + device
    elif key.backend == "vulkan":
        argv += ["--usevulkan"] + device
    elif key.backend == "cpu":
        argv.append("--usecpu")
    return argv


def _credential_opener() -> urllib.request.OpenerDirector:
    """An opener with no proxy whose redirects follow ``credential_redirects``
    (:class:`localm.http_ssl.CredentialRedirect`)."""
    from localm.http_ssl import CredentialRedirect
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), CredentialRedirect)


class _Server:
    def __init__(self, key: ServerKey, work_dir: Path) -> None:
        self.key = key
        self.work_dir = work_dir
        self.port = 0
        self.password = ""
        self.mp: Optional[_proc.ManagedProcess] = None
        self.log: collections.deque = collections.deque(maxlen=_LOG_LINES)
        self._reader: Optional[threading.Thread] = None
        self._opener = _credential_opener()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        return self.mp is not None and self.mp.poll() is None

    def log_tail(self, n: int = 8) -> str:
        lines = [ln for ln in list(self.log) if ln.strip()]
        return "\n".join(lines[-n:])

    def _read(self, mp: _proc.ManagedProcess) -> None:
        if mp.proc.stdout is None:
            return
        try:
            for line in mp.proc.stdout:
                self.log.append(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass

    def start(self, on_progress: Progress, cancel_check: CancelCheck) -> None:
        """Start the process and wait until it serves with the music models
        loaded. Raises :class:`StartError` or :class:`Cancelled`; the process is
        stopped on any failure."""
        self.port = _free_port()
        self.password = secrets.token_urlsafe(32)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        for k in ("TEMP", "TMP", "TMPDIR"):
            env[k] = str(self.work_dir)
        env["KCPP_PASSWORD"] = self.password
        env["PYTHONUNBUFFERED"] = "1"
        for name, value in (self.key.env or {}).items():
            env.pop(name, None)
            if value is not None:
                env[name] = value
        t0 = last_beat = time.monotonic()
        try:
            self.mp = _proc.start(build_argv(self.key, self.port),
                                  cwd=str(self.work_dir), env=env)
        except OSError as e:
            raise StartError(f"the music runtime could not be started: {e}") from e
        self._reader = threading.Thread(target=self._read, args=(self.mp,),
                                        name="koboldcpp-log", daemon=True)
        self._reader.start()
        deadline = t0 + START_TIMEOUT
        while True:
            if cancel_check():
                self.stop()
                raise Cancelled()
            code = self.mp.poll()
            if code is not None:
                self.stop()
                tail = self.log_tail()
                raise StartError(
                    f"the music runtime exited while loading (exit code {code}): "
                    f"{tail or 'no output'}",
                    crashed=not _mentions_memory("\n".join(self.log)))
            info = self._version()
            if info is not None:
                if self._listener_is_ours() is False:
                    self.stop()
                    raise StartError(
                        f"another program is listening on port {self.port}, which the music "
                        "runtime was started on; retry")
                if not info.get("music"):
                    self.stop()
                    raise StartError(
                        "the music runtime started but did not load the music models: "
                        f"{self.log_tail() or 'no output'}")
                on_progress(f"Music models loaded in {time.monotonic() - t0:.0f} s.")
                return
            now = time.monotonic()
            if now > deadline:
                self.stop()
                raise StartError(f"the music runtime did not finish loading in "
                                 f"{START_TIMEOUT:.0f} s: {self.log_tail() or 'no output'}")
            if now - last_beat >= HEARTBEAT_SECONDS:
                last_beat = now
                on_progress(f"Still loading the music models ({now - t0:.0f} s)...")
            time.sleep(_POLL)

    def _listener_is_ours(self) -> Optional[bool]:
        """Whether the socket listening on ``self.port`` belongs to the started
        process or its children: True, False, or None when it cannot be told
        (psutil missing or access denied)."""
        try:
            import psutil
        except ImportError:
            return None
        if self.mp is None:
            return None
        try:
            root = psutil.Process(self.mp.pid)
            procs = [root] + root.children(recursive=True)
        except psutil.Error:
            return None
        for proc in procs:
            try:
                get = getattr(proc, "net_connections", None) or proc.connections
                conns = get(kind="tcp")
            except psutil.NoSuchProcess:
                continue
            except psutil.Error:
                return None
            for c in conns:
                if c.laddr and c.laddr.port == self.port and not c.raddr:
                    return True
        return False

    def _version(self) -> Optional[dict]:
        try:
            with self._opener.open(self.base + "/api/extra/version", timeout=2) as r:
                data = json.loads(r.read())
        except (OSError, ValueError, RecursionError):
            return None
        return data if isinstance(data, dict) else None

    def request(self, path: str, body: dict, *, timeout: float,
                cancel_check: CancelCheck, on_progress: Optional[Progress] = None,
                activity: str = "Working") -> tuple[str, bytes]:
        """POST *body* to *path*; returns (content type, body). While it runs,
        *on_progress* gets "<activity> (N s)..." every ``HEARTBEAT_SECONDS``. A
        cancel stops the server, which ends the request."""
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.password})
        result: dict = {}

        def _call() -> None:
            try:
                with self._opener.open(req, timeout=timeout) as r:
                    result["ctype"] = r.headers.get("Content-Type") or ""
                    result["data"] = r.read()
            except urllib.error.HTTPError as e:
                from localm.http_ssl import credential_note
                result["error"] = credential_note(e) or f"HTTP {e.code}"
                result["http"] = True
            except (OSError, ValueError) as e:
                result["error"] = str(e) or type(e).__name__

        t = threading.Thread(target=_call, name="koboldcpp-request", daemon=True)
        t0 = last_beat = time.monotonic()
        t.start()
        while t.is_alive():
            t.join(_POLL)
            now = time.monotonic()
            if on_progress is not None and now - last_beat >= HEARTBEAT_SECONDS:
                last_beat = now
                on_progress(f"{activity} ({now - t0:.0f} s)...")
            if cancel_check():
                self.stop()
                t.join(10)
                raise Cancelled()
        if "error" in result:
            if not result.get("http") and self.mp is not None:
                try:
                    self.mp.proc.wait(timeout=_EXIT_GRACE)
                except subprocess.TimeoutExpired:
                    pass
            tail = self.log_tail()
            if not self.alive():
                raise ServerError(f"the music runtime stopped during the request "
                                  f"({result['error']}): {tail or 'no output'}")
            raise ServerError(f"the music runtime request failed ({result['error']})"
                              + (f": {tail}" if tail else ""))
        return result["ctype"], result["data"]

    def stop(self) -> None:
        mp, self.mp = self.mp, None
        if mp is not None:
            _proc.kill(mp)
        if self._reader is not None:
            self._reader.join(timeout=5)
            self._reader = None


_lock = threading.Lock()
_server: Optional[_Server] = None
_idle_timer: Optional[threading.Timer] = None
_last_used = 0.0


def _cancel_idle_timer() -> None:
    global _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
        _idle_timer = None


def _arm_idle_timer() -> None:
    global _idle_timer
    _cancel_idle_timer()
    t = threading.Timer(IDLE_SECONDS, _idle_check)
    t.daemon = True
    t.start()
    _idle_timer = t


def _idle_check() -> None:
    global _server
    if not _lock.acquire(blocking=False):
        return
    try:
        if _server is not None and time.monotonic() - _last_used >= IDLE_SECONDS - 1:
            _server.stop()
            _server = None
    finally:
        _lock.release()


def _acquire(on_progress: Progress, cancel_check: CancelCheck) -> None:
    if _lock.acquire(blocking=False):
        return
    on_progress("Waiting for the music generation already running...")
    while not _lock.acquire(timeout=_POLL):
        if cancel_check():
            raise Cancelled()


def run(runtime: Runtime, backend: str, models: ModelSet, work_dir: Path, *,
        prepare: bool, request: dict, timeout: float, lowvram: bool = False,
        device: Optional[int] = None, card: Optional[int] = None, env: Optional[dict] = None,
        on_progress: Optional[Progress] = None,
        cancel_check: Optional[CancelCheck] = None) -> bytes:
    """Generate one track and return the WAV bytes KoboldCpp produced.

    Starts (or reuses) the server for this runtime, backend and model set. When
    *prepare* is true and an LM is loaded, the request first goes through
    ``/api/extra/music/prepare`` with audio-code generation on and caption
    rewriting off; the planned fields (tempo, key, time signature, audio codes)
    are then merged under the caller's own request fields. The planner ends the
    song itself, so the track can be slightly shorter than ``duration``. *device*
    is the GPU id the server is started on (``device_for``), *card* the chosen GPU and *env* the
    variables that show it alone (:class:`ServerKey`). Raises
    :class:`StartError` when the server cannot start, :class:`ServerError` for
    any other failure, or :class:`Cancelled`."""
    global _server, _last_used
    say = on_progress or (lambda _m: None)
    cancelled = cancel_check or (lambda: False)
    _acquire(say, cancelled)
    try:
        _cancel_idle_timer()
        key = ServerKey(str(runtime.launcher), backend, models, lowvram, device, card, env,
                        _restricted_to(card, device, env))
        if _server is not None and (_server.key != key or not _server.alive()):
            _server.stop()
            _server = None
        if _server is None:
            say(f"Starting the native music runtime ({backend})...")
            srv = _Server(key, work_dir)
            srv.start(say, cancelled)
            _server = srv
        srv = _server
        try:
            body = dict(request)
            if prepare and models.lm:
                say("Planning the track (tempo, key and structure)...")
                plan_body = dict(request, gen_codes=True, rewrite_caption=False)
                _ctype, raw = srv.request("/api/extra/music/prepare", plan_body,
                                          timeout=timeout, cancel_check=cancelled,
                                          on_progress=say, activity="Still planning")
                try:
                    planned = json.loads(raw)
                except (ValueError, RecursionError) as e:
                    raise ServerError("the music planner returned an unreadable reply") from e
                if isinstance(planned, dict) and not planned.get("error"):
                    body = dict(planned)
                    body.update(request)
                elif isinstance(planned, dict):
                    say(f"The music planner failed ({planned.get('error')}); "
                        "generating from the prompt as given.")
            say("Generating the audio...")
            t_gen = time.monotonic()
            ctype, data = srv.request("/api/extra/music/generate", body,
                                      timeout=timeout, cancel_check=cancelled,
                                      on_progress=say, activity="Still generating")
            say(f"Audio generated in {time.monotonic() - t_gen:.1f} s.")
        except Cancelled:
            _server = None
            raise
        except ServerError:
            if not srv.alive():
                srv.stop()
                _server = None
            raise
        if not data:
            raise ServerError("the music runtime returned no audio" +
                              (f": {srv.log_tail()}" if srv.log_tail() else ""))
        if "wav" not in ctype.lower() and not data.startswith(b"RIFF"):
            raise ServerError(f"the music runtime returned {ctype or 'unknown content'}, "
                              "not WAV audio")
        return data
    finally:
        _last_used = time.monotonic()
        if _server is not None:
            _arm_idle_timer()
        _lock.release()


def _stop_at_exit() -> None:
    global _server
    if not _lock.acquire(timeout=5):
        return
    try:
        _cancel_idle_timer()
        if _server is not None:
            _server.stop()
            _server = None
    finally:
        _lock.release()


atexit.register(_stop_at_exit)


def _stop_server() -> bool:
    """Stop the server localm started. True once its process has exited; when it
    is still running after the kill it stays recorded (``running_pid`` keeps
    reporting it), a warning is logged and False is returned. Caller must hold
    ``_lock`` and have checked that a server is recorded."""
    global _server
    srv = _server
    if srv is None:
        return True
    mp = srv.mp
    srv.stop()
    srv.mp = mp
    if mp is not None and srv.alive():
        from localm.debuglog import logger
        logger.warning("koboldcpp music: the server (pid %s) is still running after it "
                       "was stopped", getattr(mp, "pid", None))
        return False
    _server = None
    return True


def stop(cancel_check: Optional[CancelCheck] = None) -> bool:
    """Stop the music server if one is running. True when one was stopped (its
    process has exited). While
    waiting for a running job, ``cancel_check`` is polled; when it turns true the
    server is left running and False is returned."""
    global _server
    while not _lock.acquire(timeout=_POLL):
        if cancel_check is not None and cancel_check():
            return False
    try:
        _cancel_idle_timer()
        if _server is None:
            return False
        return _stop_server()
    finally:
        _lock.release()


def stop_if_idle() -> Optional[bool]:
    """Stop the music server when no generation holds it, without waiting for
    one. None when a generation holds it (the server is left running);
    otherwise True once no server is running, False when it kept running."""
    if not _lock.acquire(blocking=False):
        return None
    try:
        _cancel_idle_timer()
        if _server is not None:
            return _stop_server()
        return True
    finally:
        _lock.release()


def is_busy() -> bool:
    """Whether a generation holds the server lock. Takes no lock."""
    return _lock.locked()


def running_pid() -> Optional[int]:
    """The PID of the music server localm started, if it is running."""
    srv = _server
    if srv is None or srv.mp is None or not srv.alive():
        return None
    return srv.mp.pid
