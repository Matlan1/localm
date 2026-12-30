# SPDX-License-Identifier: AGPL-3.0-or-later
"""MCP tools that run a local generation pipeline: ``generate_image`` (the
image plugin's backend: built-in stable-diffusion.cpp or ComfyUI) and the coder
agent, in this process: ``run_coder_task`` (one call that returns the result),
and ``start_coder_task``, ``coder_task_status`` and ``cancel_coder_task`` (a
task that runs on while the client asks for its state).

The coder tools read the server's log, progress and cancel functions from the
server module at call time, so they resolve to whatever that module currently
binds.
"""

from __future__ import annotations

import os
import secrets
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from localm import pathsafe
from localm.pathsafe import is_unc_or_device_path

from .. import server as _srv
from ..server import (EngineCache, ModelEvictedError, ModelLoadSkipped, _quiet_stdout,
                      _text_result, bool_arg)
from ._common import MODEL_PARAM


def _peer_unusable(error: BaseException) -> bool:
    """True for a failure that means another instance's copy of a model cannot
    be used: that instance could not be reached or did not answer, or it
    refused the credential. An HTTP error it answered with is not one."""
    import requests
    from localm.plugins.coder.backends.http import CoderAuthError
    if isinstance(error, CoderAuthError):
        return True
    return (isinstance(error, requests.RequestException)
            and not isinstance(error, requests.HTTPError))


class PeerCoderBackend:
    """The coder backend for a model another localm instance has loaded.

    Every call goes to that instance through *http* until one fails in a way
    ``_peer_unusable`` accepts; then the instance is dropped from *engines*,
    the model is loaded here and pinned until ``release()``, and that call and
    every later one are answered by this server's own copy. No switch happens
    after ``cancel()`` or ``release()``. A sub-agent cannot ask for a
    different model on this backend. Any other attribute is the current
    backend's."""

    supports_model_override = False

    def __init__(self, engines: EngineCache, name: str, peer, http) -> None:
        self._engines = engines
        self._name = name
        self._peer = peer
        self._http = http
        self._current = http
        self._local = None
        self._released = False
        self._cancel_reason = None
        self._switch_lock = threading.Lock()

    def __getattr__(self, attr):
        current = self.__dict__.get("_current")
        if current is None:
            raise AttributeError(attr)
        return getattr(current, attr)

    @property
    def local_engine(self):
        """This server's engine the run moved to, or None while it has not."""
        return self._local[0] if self._local else None

    def chat(self, messages: list, **kwargs) -> str:
        backend = self._current
        try:
            return backend.chat(messages, **kwargs)
        except Exception as e:
            if not self._switch(backend, e):
                raise
        return self._current.chat(messages, **kwargs)

    def chat_stream(self, messages: list, on_reasoning=None, **kwargs):
        backend = self._current
        started = False

        def _reasoning(piece):
            nonlocal started
            started = True
            if on_reasoning is not None:
                on_reasoning(piece)

        try:
            for piece in backend.chat_stream(messages, on_reasoning=_reasoning, **kwargs):
                started = True
                yield piece
            return
        except Exception as e:
            if started or not self._switch(backend, e):
                raise
        yield from self._current.chat_stream(messages, on_reasoning=on_reasoning, **kwargs)

    def _switch(self, failed, error: BaseException) -> bool:
        """Move the run to a copy loaded here when *error*, raised by *failed*,
        means the peer can no longer be used. Returns whether later calls go
        to that copy. Raises when loading it here failed."""
        if failed is not self._http or not _peer_unusable(error):
            return False
        with self._switch_lock:
            if self._local is not None:
                return True
            if self._released or self._cancel_reason is not None:
                return False
            _srv._log(f"the localm instance answering {self._name} for a coder "
                      f"task failed ({error}); loading it here")
            try:
                engine = self._engines.load_here_instead_of(self._name, self._peer)
            except Exception as e:
                raise RuntimeError(
                    f"the localm instance answering {self._name} failed ({error}), "
                    f"and loading {self._name} here failed: {e}") from e
            try:
                from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
                local = SharedEngineBackend(
                    engine, self._name, lock=self._engines.generation_lock(engine),
                    still_resident=lambda: self._engines.is_resident(self._name, engine))
            except Exception:
                self._engines.unpin(engine)
                raise
            self._local = (engine, local)
            self._current = local
        if self._cancel_reason is not None:
            local.cancel(self._cancel_reason)
        return True

    def cancel(self, reason: str = "cancelled") -> None:
        """Refuse any later switch, and cancel the current backend when it can
        be cancelled."""
        self._cancel_reason = reason or "cancelled"
        abort = getattr(self._current, "cancel", None)
        if callable(abort):
            abort(self._cancel_reason)

    def release(self) -> None:
        """Refuse any later switch, and unpin the copy loaded here, if any."""
        with self._switch_lock:
            if self._released:
                return
            self._released = True
            local = self._local
        if local is not None:
            self._engines.unpin(local[0])


def coder_engine(engines: EngineCache, decision):
    """The loaded engine for a coder task under *decision*: each routed
    candidate in order, then the model the task would otherwise use. A
    candidate that cannot be built or loaded is skipped. Returns
    ``(engine, name, decision)``, the decision rewritten to name the model
    whose engine is returned. Raises what getting that last model raised."""
    from localm.inference.http_server import RouteRefused
    names = list(decision.candidates or (decision.resolved,)) if decision.routed else []
    load_errors = []
    skipped = []
    refused = None
    for name in names:
        try:
            with _quiet_stdout():
                engine = engines.get_loaded_chat(
                    name, skip_if_latched=name != decision.current,
                    routed=name != decision.current)
        except ModelLoadSkipped as e:
            skipped.append(e.skipped)
            _srv._log(f"not loading {name} for a coder task: {e}")
            continue
        except RouteRefused as e:
            refused = refused or e
            _srv._log(f"not loading {name} for a coder task: {e.reason}")
            continue
        except Exception as e:
            load_errors.append(f"{name}: {e}")
            _srv._log(f"warning: could not load {name} for a coder task: {e}")
            continue
        if skipped:
            decision = decision.with_skipped(skipped)
        if name != decision.resolved:
            decision = decision.answered_by(name)
        return engine, name, decision
    with _quiet_stdout():
        engine = engines.get_loaded_chat(decision.current)
    if skipped:
        decision = decision.with_skipped(skipped)
    if decision.routed and refused is not None:
        decision = decision.asked(refused.model, refused.fit, load_errors)
    elif decision.routed:
        decision = decision.without_route(load_errors)
    return engine, decision.current, decision


_MCP_IMAGES_DIR = "mcp-images"
_OUTPUT_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def _inside(path: Path, root: Path) -> bool:
    """True when the resolved *path* is *root* or below it."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


# Seconds between two "still working" progress messages of a run_coder_task
# call that asked for progress.
_HEARTBEAT_S = 60.0

# Ended tasks of start_coder_task kept for coder_task_status; the oldest ended
# one is dropped past this.
_KEPT_ENDED_JOBS = 50


def _minutes(seconds: float) -> str:
    """*seconds* as ``12m`` or ``1h 05m``."""
    m = int(seconds // 60)
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m}m"


class _CoderRun:
    """One prepared coder task: its agent (built and on a pinned engine), the
    task text, the caller's timeout in seconds (None: no limit) counted from
    *started* (``time.monotonic``), the routing decision, and *release*, which
    unpins the engine."""

    def __init__(self, *, agent, task: str, cwd: str, timeout, started: float,
                 release, decision) -> None:
        self.agent = agent
        self.task = task
        self.cwd = cwd
        self.timeout = timeout
        self.started = started
        self.release = release
        self.decision = decision

    def remaining(self):
        """Seconds left of the timeout, or None when there is none."""
        if self.timeout is None:
            return None
        return self.timeout - (time.monotonic() - self.started)


class _CoderJob:
    """A coder task started by start_coder_task. ``cancel`` is set to give it
    up; ``ended`` is set once its result is in. Thread-safe."""

    def __init__(self, job_id: str, task: str) -> None:
        self.id = job_id
        self.task = task
        self._agent = None
        self._turns = 0
        self.started_at = time.monotonic()
        self._ended_at: float | None = None
        self.cancel = threading.Event()
        self.ended = threading.Event()
        self._lock = threading.Lock()
        self._progress = ""
        self._text = ""
        self.is_error = False
        self.end = ""                  # run_end.end_of, once a run has ended
        self._loading = True

    def note_progress(self, text: str) -> None:
        with self._lock:
            self._progress = text

    def attach(self, agent) -> None:
        """The task's agent, once it is built; its turns count from then on."""
        with self._lock:
            self._agent = agent
            self._loading = False

    def loading(self) -> bool:
        """Whether the task is still loading its model."""
        with self._lock:
            return self._loading

    def finish(self, text: str, is_error: bool, end: str = "") -> None:
        """Record the result and let go of the agent."""
        with self._lock:
            self._text = text
            self.is_error, self.end = is_error, end
            if self._agent is not None:
                self._turns = self._agent.turns
            self._agent = None
            self._loading = False
            self._ended_at = time.monotonic()
        self.ended.set()

    def _counts(self) -> tuple[str, int]:
        """How long the task has run (or ran) and its turns so far."""
        with self._lock:
            end = self._ended_at if self._ended_at is not None else time.monotonic()
            turns = self._agent.turns if self._agent is not None else self._turns
        return _minutes(end - self.started_at), turns

    def state(self) -> str:
        """"running", "cancelling", "done", "tests fail", "failed" or "cancelled"."""
        if not self.ended.is_set():
            return "cancelling" if self.cancel.is_set() else "running"
        if self.cancel.is_set():
            return "cancelled"
        from localm.plugins.coder.run_end import TESTS_FAIL
        return self.end if self.end == TESTS_FAIL else "failed" if self.is_error else "done"

    def summary(self) -> str:
        """One line: id, state, time, turns and the start of the task."""
        task = " ".join(self.task.split())
        if len(task) > 80:
            task = task[:77] + "..."
        took, turns = self._counts()
        return f"{self.id}: {self.state()}, {took}, {turns} turns - {task}"

    def report(self) -> str:
        """The task's state and, once it has ended, its result; while it runs,
        its latest progress."""
        with self._lock:
            progress, text = self._progress, self._text
        took, turns = self._counts()
        head = f"Coder task {self.id}: {self.state()} after {took}, {turns} turns."
        if self.ended.is_set():
            return f"{head}\n\n{text}"
        return head + (f"\nNow: {progress}" if progress else "")


class _CoderJobs:
    """The tasks started by start_coder_task in this server, by id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _CoderJob] = {}

    def add(self, task: str) -> _CoderJob:
        with self._lock:
            ended = [j for j in self._jobs.values() if j.ended.is_set()]
            for old in ended[:max(0, len(ended) - _KEPT_ENDED_JOBS + 1)]:
                del self._jobs[old.id]
            job_id = secrets.token_hex(4)
            while job_id in self._jobs:
                job_id = secrets.token_hex(4)
            job = self._jobs[job_id] = _CoderJob(job_id, task)
        return job

    def get(self, job_id: str):
        with self._lock:
            return self._jobs.get(job_id)

    def drop(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def list(self) -> list:
        with self._lock:
            return list(self._jobs.values())

    def cancel_all(self, grace_s: float = 30.0) -> None:
        """Cancel every running task and wait up to *grace_s* seconds in all
        for them to end. A task still running then is logged."""
        running = [j for j in self.list() if not j.ended.is_set()]
        for job in running:
            job.cancel.set()
        deadline = time.monotonic() + grace_s
        for job in running:
            if not job.ended.wait(max(0.0, deadline - time.monotonic())):
                _srv._log(f"warning: coder task {job.id} was still winding down "
                          "when the server stopped")


def build(engines: EngineCache, coder_shell: bool = False,
          coder_root: Path | None = None) -> dict[str, dict]:
    """``generate_image`` and the coder tools (``run_coder_task``,
    ``start_coder_task``, ``coder_task_status``, ``cancel_coder_task``). The
    coder agent runs on an engine from *engines*, pinned for the length of the
    run.

    *coder_shell*: the operator allowed the coder to run shell commands
    unattended; without it ``run_coder_task`` never auto-approves shell, whatever
    ``yes`` or a project config say. *coder_root*: when set, ``cwd`` must resolve
    inside it."""
    def generate_image(args: dict) -> dict:
        prompt = args.get("prompt", "")
        if not prompt:
            return _text_result("'prompt' is required", is_error=True)
        from localm.audit import SessionMode, effective_mode, privacy_keeps
        from localm.config import home_dir
        from localm.media import held
        from localm.media import paths as _media_paths

        home = home_dir().resolve()
        is_privacy = effective_mode("mcp") == SessionMode.PRIVACY
        holding = (is_privacy and not args.get("output_path")
                   and not privacy_keeps("media"))

        def _confine_output(raw: str) -> Path:
            """Resolve an MCP ``output_path`` to a NEW image file in a
            generated-media folder of the data dir: ``mcp-images`` (where a
            relative path is placed) or the image gallery (``gui_images``),
            given as an absolute path.

            Raises ``ValueError`` when the path is outside those folders, is a
            UNC/device path or carries a reserved character (via
            ``pathsafe.confined_absolute_or_under``), does not end in an image
            extension, or names a file (or its ``.json`` sidecar) that already
            exists. The message never echoes the client-supplied string. The
            path is not created here; ``_reserve`` does that."""
            refused = ValueError(
                "output_path must name a new image file ("
                + ", ".join(_OUTPUT_IMAGE_SUFFIXES)
                + f") in the data dir's {_MCP_IMAGES_DIR} or "
                f"{_media_paths.IMAGE_DIR_NAME} folder")
            expanded = str(Path(raw).expanduser())
            mcp_root = home / _MCP_IMAGES_DIR
            absolute = Path(expanded).is_absolute()
            roots = ([mcp_root, home / _media_paths.IMAGE_DIR_NAME] if absolute
                     else [mcp_root])
            resolved = None
            for root in roots:
                try:
                    resolved = pathsafe.confined_absolute_or_under(root, expanded)
                except ValueError:
                    continue
                if resolved != root.resolve():
                    break
                resolved = None
            if resolved is None:
                raise refused
            if resolved.suffix.lower() not in _OUTPUT_IMAGE_SUFFIXES:
                raise refused
            sidecar = resolved.with_suffix(resolved.suffix + ".json")
            named = Path(expanded) if absolute else mcp_root / expanded
            if any(os.path.lexists(c) for c in (named, resolved, sidecar)):
                raise refused
            return resolved

        def _reserve(path: Path) -> None:
            """Create *path* as an empty file, failing if anything exists there,
            so the backend only ever replaces a file this call created. Raises
            ``ValueError`` when the name is taken and ``OSError`` when the file
            cannot be created."""
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(path, "xb"):
                    pass
            except FileExistsError as e:
                raise ValueError("output_path names a file that already exists") from e

        def _release(path: Path) -> None:
            """Remove the reservation of *path* when nothing was written into it."""
            try:
                if path.stat().st_size == 0:
                    path.unlink()
            except OSError as e:
                from localm.debuglog import logger
                logger.warning("could not remove the empty image placeholder (%s)", e)

        try:
            out_arg = args.get("output_path")
            out = (_confine_output(out_arg) if out_arg
                   else (held.folder("image") if holding else home / _MCP_IMAGES_DIR)
                   / f"mcp-{int(time.time())}-{secrets.token_hex(4)}.png")
            # input_image is a READ that is then UPLOADED to ComfyUI, over an
            # api_url sanitize_comfy_url permits to be a LAN or public host on
            # plaintext http, so it is read-AND-TRANSMIT and the data dir is the
            # wrong boundary for it. Same policy the image/video HTTP routes use
            # (uploads inbox + the generated-media galleries) plus this tool's own
            # output folder, via the non-HTTP
            # entry point so a refusal becomes an error REPLY here rather than an
            # HTTPException escaping the stdio handler. InputImageRefused is a
            # ValueError, so the existing except catches it.
            input_p = (_media_paths.check_input_image(args["input_image"],
                                                      extra_dirs=(_MCP_IMAGES_DIR,))
                       if args.get("input_image") else None)
        except ValueError as e:
            return _text_result(str(e), is_error=True)
        except OSError as e:
            return _text_result(
                f"could not create the output folder: {e.strerror or type(e).__name__}",
                is_error=True)

        # The ComfyUI generator builds its own rich Console / Progress on stdout;
        # the JSON-RPC frame stream lives on stdout too, so route any stray
        # output to stderr or it corrupts the protocol.
        from localm.plugins.lookup import PluginUnavailable, plugin_api
        try:
            image_backend = plugin_api("image", "backend")
        except PluginUnavailable as e:
            return _text_result(str(e), is_error=True)

        def _generate():
            with _quiet_stdout():
                ok, message, _path = image_backend.generate_media(
                    prompt, out,
                    guidance=args.get("guidance"),
                    negative_prompt=args.get("negative_prompt"),
                    seed=args.get("seed"),
                    input_image=input_p,
                    denoise=args.get("denoise"),
                    write_sidecar=not is_privacy,
                    privacy=is_privacy,
                    on_progress=_srv.report_progress if _srv.progress_asked() else None,
                )
            return ok, message

        try:
            _reserve(out)
        except ValueError as e:
            return _text_result(str(e), is_error=True)
        except OSError as e:
            return _text_result(
                f"could not create the output file: {e.strerror or type(e).__name__}",
                is_error=True)
        ok = False
        try:
            ok, message = _generate()
        finally:
            if not ok:
                _release(out)
        if ok and holding:
            held.set_owner("image", out.name, None)
            message += (f"\nPrivacy mode: {out} is not kept. It is removed when this MCP server "
                        "stops; copy it, or pass output_path, to keep it.")
        return _text_result(message, is_error=not ok)

    def _check_coder_args(args: dict):
        """Check *args* of one coder task without loading anything. Returns
        ``(checked, None)``, or ``(None, error_result)``; *checked* is what
        :func:`_load_coder_run` takes."""
        task = args.get("task", "")
        if not task:
            return None, _text_result("'task' is required", is_error=True)
        cwd = args.get("cwd", "")
        if not cwd:
            return None, _text_result(
                "'cwd' is required (the project directory to work in)", is_error=True)
        # `cwd` is MCP-client-supplied, same as pull_model's `repo` above:
        # refuse UNC/device syntax unconditionally, BEFORE is_dir() below ever
        # runs. is_dir() dials SMB for a UNC target exactly like exists() does.
        if is_unc_or_device_path(cwd):
            return None, _text_result(
                "'cwd' must be a local directory path, not a UNC or device path.",
                is_error=True)
        cwd_path = Path(cwd).expanduser()
        if not cwd_path.is_dir():
            return None, _text_result(f"cwd is not a directory: {cwd_path}", is_error=True)
        if coder_root is not None and not _inside(cwd_path.resolve(), coder_root):
            return None, _text_result(
                "'cwd' must be inside the folder this server was started with "
                "(--coder-root).", is_error=True)

        # The coder Agent runs IN THIS PROCESS on an engine from this server's
        # own EngineCache: one resident model serves chat, embed and every
        # coder task, and no per-project server is spawned. The project's own
        # .localcoder/config.toml is honoured exactly as `localm coder` does.
        from localm.plugins.coder import runner as coder_runner
        from localm.plugins.coder.project_config import ProjectConfigUnreadable

        work_dir = cwd_path.resolve()
        max_turns = args.get("max_turns")
        if max_turns is not None:
            try:
                max_turns = int(max_turns)
            except (TypeError, ValueError):
                return None, _text_result("'max_turns' must be an integer", is_error=True)
            if max_turns < 0:
                return None, _text_result("'max_turns' must be 0 (no turn limit) or more",
                                          is_error=True)
        # Shell approval is the operator's launch decision (--coder-shell):
        # without it `yes` is not honoured, an unattended run ignores the
        # project's auto_approve, and file writes still happen while run_shell
        # is denied.
        try:
            cfg = coder_runner.resolve_task_config(
                work_dir, model=args.get("model") or None, max_turns=max_turns,
                yes=bool_arg(args, "yes", False) and coder_shell, unattended=True)
        except ProjectConfigUnreadable as e:
            return None, _text_result(f"Project config could not be read: {e}",
                                      is_error=True)
        except coder_runner.InvalidSessionMode as e:
            return None, _text_result(str(e), is_error=True)
        toolchains = args.get("toolchains")
        if toolchains is not None and not isinstance(toolchains, dict):
            return None, _text_result("'toolchains' must be an object mapping a "
                                      "language to a path", is_error=True)
        if toolchains and not coder_shell:
            return None, _text_result(
                "'toolchains' runs the named programs, so it needs the server to allow "
                "the coder's shell (--coder-shell).", is_error=True)
        if any(is_unc_or_device_path(str(v)) for v in (toolchains or {}).values()):
            return None, _text_result("A toolchain path must be a local file, not a "
                                      "UNC or device path.", is_error=True)
        language = args.get("language")
        if language is not None and not isinstance(language, (str, list)):
            return None, _text_result(
                "'language' must be a string such as \"python@3.13\"", is_error=True)
        from localm.plugins.coder.toolchains import ToolchainError, session_context
        try:
            language_context = session_context(work_dir, language or (), toolchains,
                                               restricted=not coder_shell)
        except (ValueError, ToolchainError, ProjectConfigUnreadable) as e:
            return None, _text_result(f"Language settings: {e}", is_error=True)
        timeout = args.get("timeout_seconds")
        if timeout is not None:
            if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                    or timeout < 0):
                return None, _text_result(
                    "'timeout_seconds' must be a number of seconds, or 0 for no "
                    "time limit", is_error=True)
            timeout = float(timeout) or None
        # One deadline for the whole task: the model load and the agent's
        # construction spend from the same budget as the run.
        started = time.monotonic()
        return SimpleNamespace(task=task, work_dir=work_dir, cfg=cfg, timeout=timeout,
                               started=started, language_context=language_context), None

    def _load_coder_run(checked):
        """Pick and pin the engine and build the agent for *checked* (from
        :func:`_check_coder_args`). Returns ``(run, None)``, or
        ``(None, error_result)`` when the task cannot start; on that path
        nothing stays pinned."""
        from localm.plugins.coder import runner as coder_runner
        from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
        from localm.plugins.coder.providers import OWNER
        task, work_dir, cfg = checked.task, checked.work_dir, checked.cfg
        timeout, started = checked.timeout, checked.started
        language_context = checked.language_context

        # A model name from the client or the project config is registry-gated
        # by resolve_model; the operator's own --model default is the only path
        # allowed through. A named model is used as named; without one, a
        # default model that cannot emit structured tool calls, or whose
        # trained window is too small for the task text, gives way to an
        # installed model that has what it lacks.
        try:
            decision = engines.route(cfg.model, [{"role": "user", "content": task}],
                                     required=("tool_use",), pinned=bool(cfg.model))
        except ValueError as e:
            return None, _text_result(str(e), is_error=True)
        try:
            engine, model_name, decision = coder_engine(engines, decision)
        except ValueError as e:
            return None, _text_result(str(e), is_error=True)
        except Exception as e:
            return None, _text_result(f"coder task failed to start: {e}", is_error=True)
        peer_backend = None
        if engines.is_peer(engine):
            # Another localm instance's loaded copy, reached over its own API;
            # the model is loaded here if that instance stops answering.
            from localm.plugins.coder.backends.http import HTTPBackend
            peer_http = HTTPBackend(
                engine._base, model=getattr(engine, "_model", None) or model_name,
                api_key=getattr(engine, "_token", None) or "localm",
                localm_server=True, trusted_peer=True)
            peer_http.session_mode = cfg.session_mode
            backend = peer_backend = PeerCoderBackend(engines, model_name, engine,
                                                      peer_http)
        else:
            backend = SharedEngineBackend(
                engine, model_name, lock=engines.generation_lock(engine),
                still_resident=lambda: engines.is_resident(model_name, engine))

        if coder_runner.unattended_shell_gated(task, cfg.auto_approve):
            _srv._log("coder task: run_shell is denied for this run "
                      + ("(no 'yes')" if coder_shell
                         else "(server started without --coder-shell)"))

        def _release():
            engines.unpin(engine)
            if peer_backend is not None:
                peer_backend.release()

        # Pinned for the whole run; released on the worker thread when the run
        # ends, even after a timeout has abandoned it.
        try:
            engines.pin(engine)
        except ModelEvictedError as e:
            return None, _text_result(f"coder task failed to start: {e}", is_error=True)
        try:
            with _quiet_stdout():
                agent = coder_runner.build_agent(
                    backend, work_dir, task=task, max_turns=cfg.max_turns,
                    auto_approve=cfg.auto_approve,
                    always_confirm=cfg.always_confirm,
                    session_mode=cfg.session_mode, gen_kw=cfg.gen_kw,
                    browser_enabled=coder_runner.browser_enabled(),
                    server_side=True, language_context=language_context,
                    payer=OWNER)
            from localm.plugins.coder.turn_limit import FOR_MCP
            agent.turn_limit_reader = FOR_MCP
        except Exception as e:
            _release()
            return None, _text_result(f"coder task failed to start: {e}", is_error=True)
        run = _CoderRun(agent=agent, task=task, cwd=str(work_dir), timeout=timeout,
                        started=started, release=_release, decision=decision)
        left = run.remaining()
        if left is not None and left <= 0:
            try:
                with _quiet_stdout():
                    coder_runner.finish_agent(agent)
            finally:
                _release()
            return None, _text_result(
                f"coder task timed out after {timeout:g}s before it could start: "
                "loading the model and preparing the agent used the whole budget",
                is_error=True)
        return run, None

    def _prepare_coder_run(args: dict):
        """:func:`_check_coder_args`, then :func:`_load_coder_run`."""
        checked, error = _check_coder_args(args)
        if error is not None:
            return None, error
        return _load_coder_run(checked)

    def _execute(run: _CoderRun, cancel, tick=None):
        """Run *run* to its end, its timeout or *cancel*; the result text, whether
        it is an error (one whose tests fail is none) and how the run ended."""
        from localm.plugins.coder import runner as coder_runner
        from localm.plugins.coder.run_end import NOT_FINISHED, TESTS_FAIL
        try:
            with _quiet_stdout():
                result = coder_runner.run_task_with_timeout(
                    run.agent, run.task, run.remaining(), on_finished=run.release,
                    requested_timeout=run.timeout, cancel=cancel, tick=tick,
                    tick_s=_HEARTBEAT_S)
        except Exception as e:
            return f"coder task failed to run: {e}\n\n[end={NOT_FINISHED}]", True, NOT_FINISHED
        denied = coder_runner.describe_denied(result.denied)
        meta = (f"\n\n[turns={result.turns} tokens={result.total_tokens} "
                f"success={result.success} denied={len(result.denied)} end={result.end}]")
        from .chat import routing_note
        note = routing_note(run.decision)
        if note:
            meta = "\n\n" + note + meta[1:]
        from localm.plugins.coder.demands import kept_note
        kept = run.agent.kept_asks - run.agent._gone_asks      # what went in this run is in its text
        said = "".join(f"\n\n[project] {note}" for note in [
            *run.agent.demand_notes, *([kept_note(kept)] if kept else [])])
        text = result.response + ("\n\n[denied] " + denied if denied else "") + said + meta
        return text, not (result.success or result.end == TESTS_FAIL), result.end

    def run_coder_task(args: dict) -> dict:
        cancel = _srv.call_cancel_event()
        if cancel is not None and cancel.is_set():
            return _text_result("coder task cancelled by the caller before it started",
                                is_error=True)
        run, error = _prepare_coder_run(args)
        if error is not None:
            return error
        assert run is not None
        # Progress goes to this call's client, and only while the call is open: a
        # run abandoned at its timeout must not report into a later call.
        call_open = threading.Event()
        call_open.set()
        report = _srv.call_progress_reporter()
        run.agent.report_progress = True
        run.agent.progress_sink = (
            lambda text: report(text) if call_open.is_set() else None)

        def _heartbeat(waited: float) -> None:
            if call_open.is_set():
                report(f"still working: {_minutes(waited)} so far, {run.agent.turns} turns")

        try:
            text, is_error, _end = _execute(run, cancel, _heartbeat)
        finally:
            call_open.clear()
        return _text_result(text, is_error=is_error)

    jobs = _CoderJobs()
    _srv.on_shutdown(jobs.cancel_all)

    def start_coder_task(args: dict) -> dict:
        checked, error = _check_coder_args(args)
        if error is not None:
            return error
        assert checked is not None
        job = jobs.add(checked.task)
        job.note_progress("loading the model")

        def _run_job() -> tuple[str, bool, str]:
            with _srv.progress_to(job.note_progress):
                run, error = _load_coder_run(checked)
            if error is not None:
                return error["content"][0]["text"], True, ""
            assert run is not None
            if job.cancel.is_set():
                try:
                    with _quiet_stdout():
                        from localm.plugins.coder import runner as coder_runner
                        coder_runner.finish_agent(run.agent)
                finally:
                    run.release()
                return "coder task cancelled by the caller before it started", True, ""
            job.attach(run.agent)
            run.agent.report_progress = True
            run.agent.progress_sink = job.note_progress
            return _execute(run, job.cancel)

        def _work() -> None:
            text, is_error, end = "coder task ended without a result", True, ""
            try:
                text, is_error, end = _run_job()
            except BaseException as e:
                _srv._log(f"coder task {job.id} failed: {e!r}")
                text, is_error = f"coder task failed: {e}", True
                if not isinstance(e, Exception):
                    raise
            finally:
                job.finish(text, is_error, end)

        try:
            threading.Thread(target=_work, name=f"coder-job-{job.id}",
                             daemon=True).start()
        except Exception as e:
            jobs.drop(job.id)
            return _text_result(f"coder task failed to start: {e}", is_error=True)
        return _text_result(
            f"Started coder task {job.id}. Ask coder_task_status with task_id "
            f"\"{job.id}\" for its progress and, once it has ended, its result; "
            "cancel_coder_task stops it. Loading the model counts as part of the task.")

    def coder_task_status(args: dict) -> dict:
        task_id = args.get("task_id")
        if task_id in (None, ""):
            listed = jobs.list()
            if not listed:
                return _text_result("No coder tasks were started on this server.")
            return _text_result("\n".join(j.summary() for j in listed))
        if not isinstance(task_id, str):
            return _text_result("'task_id' must be a string", is_error=True)
        wait = args.get("wait_seconds", 0)
        if (isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait < 0):
            return _text_result("'wait_seconds' must be 0 or more", is_error=True)
        job = jobs.get(task_id)
        if job is None:
            return _text_result(f"No coder task {task_id!r} on this server.",
                                is_error=True)
        cancel = _srv.call_cancel_event()
        deadline = time.monotonic() + float(wait)
        while not job.ended.is_set():
            left = deadline - time.monotonic()
            if left <= 0 or (cancel is not None and cancel.is_set()):
                break
            job.ended.wait(min(left, 0.25))
        return _text_result(job.report(), is_error=job.is_error)

    def cancel_coder_task(args: dict) -> dict:
        task_id = args.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            return _text_result("'task_id' is required", is_error=True)
        job = jobs.get(task_id)
        if job is None:
            return _text_result(f"No coder task {task_id!r} on this server.",
                                is_error=True)
        if job.ended.is_set():
            return _text_result(f"Coder task {task_id} has already ended.\n\n"
                                + job.report(), is_error=job.is_error)
        job.cancel.set()
        if job.loading():
            return _text_result(
                f"Coder task {task_id} is being cancelled. Its model is still "
                "loading: the task ends once the load has finished, before any "
                "tool call runs. coder_task_status reports when it has ended.")
        return _text_result(
            f"Coder task {task_id} is being cancelled: no further tool call runs. "
            "coder_task_status reports when it has ended.")

    if coder_shell:
        yes_description = (
            "Auto-approve shell commands too, not just file writes (default "
            "false: shell calls are denied without this since there is no TTY "
            "to confirm them)")
    else:
        yes_description = (
            "Accepted for compatibility. This server was started without "
            "--coder-shell, so shell calls are always denied and file writes "
            "are the only thing auto-approved")

    coder_task_schema = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The task to perform"},
            "cwd":  {"type": "string",
                     "description": "Project directory the agent should work in"},
            "model": MODEL_PARAM,
            "max_turns": {"type": "integer",
                          "description": ("Turn limit: the most agent turns the task makes "
                                          "(default: 40); 0 is no turn limit")},
            "yes": {"type": "boolean", "description": yes_description},
            "language": {"type": "string",
                         "description": ("The project's language and version, "
                                         "such as python@3.13 or cpp@20, or one "
                                         "folder's: frontend/=typescript@5.6; "
                                         "several comma separated. Default: "
                                         "detected from the build files nearest "
                                         "each file.")},
            "toolchains": {"type": "object",
                           "additionalProperties": {"type": "string"},
                           "description": ("Interpreter or compiler path per "
                                           "language or folder/language, such as "
                                           "{\"python\": \"/usr/bin/python3.13\", "
                                           "\"frontend/node\": \"<path to node>\"}; "
                                           "its version is read from the binary. "
                                           "Needs the server's --coder-shell.")},
            "timeout_seconds": {"type": "number",
                                "description": ("Give up after this many seconds (default: "
                                                "no time limit; 0 also means none). Loading "
                                                "the model and preparing the agent count "
                                                "against it: a load that outlasts it ends the "
                                                "task as soon as the load finishes. On expiry "
                                                "during the run, the run is cancelled")},
        },
        "required": ["task", "cwd"],
    }

    return {
        "generate_image": {
            "description": ("Generate an image locally with the image plugin's backend "
                            "(the built-in stable-diffusion.cpp runtime, or ComfyUI). "
                            "Returns the saved file path and seed."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt":          {"type": "string", "description": "Image description"},
                    "output_path":     {"type": "string", "description": "New image file to write: a relative path under <data dir>/mcp-images/, or an absolute path inside <data dir>/mcp-images/ or <data dir>/gui_images/; .png, .jpg, .jpeg or .webp; an existing file is refused (default: a new file in <data dir>/mcp-images/, or in privacy mode a file removed when this server stops)"},
                    "negative_prompt": {"type": "string", "description": "Things to avoid"},
                    "seed":            {"type": "integer", "description": "Reproducibility seed"},
                    "guidance":        {"type": "number", "description": "Guidance scale (default 3.5)"},
                    "input_image":     {"type": "string", "description": "Existing image for img2img"},
                    "denoise":         {"type": "number", "description": "img2img change amount 0-1"},
                },
                "required": ["prompt"],
            },
            "handler": generate_image,
        },
        "run_coder_task": {
            "description": (
                "Delegate a whole coding task (read/edit files, run shell commands, "
                "git, tests) to localm's own offline agent, running entirely on a "
                "local model. Blocks until the task finishes, then returns the "
                "agent's final result - use this to hand off a self-contained "
                "sub-task instead of doing it turn-by-turn yourself. There is no "
                "time limit unless you pass timeout_seconds; a slow model can take "
                "a long time, so a client whose own tool-call timeout is short "
                "should use start_coder_task instead. The server answers other "
                "requests while the task runs. Cancelling the call stops the task. "
                "Nobody can confirm a tool call during the run: a call "
                "the agent makes that needs a confirmation is denied, the result "
                "names it and reports success=False. "
                "The last line of the result says how a task that ran has ended: "
                "end=finished; end=tests fail (the work is there, the failing tests "
                "are named: ask for them to be fixed, do not start the same task "
                "again); end=not finished or end=stopped, both reported as an error."
            ),
            "inputSchema": coder_task_schema,
            "handler": run_coder_task,
        },
        "start_coder_task": {
            "description": (
                "Start the same coding task as run_coder_task in the background and "
                "return its task id at once. Ask coder_task_status for its progress "
                "and its result; cancel_coder_task stops it. Use this when the task "
                "may outlast your own tool-call timeout. The task runs until it "
                "ends, its timeout_seconds pass, it is cancelled, or this server "
                "stops."
            ),
            "inputSchema": coder_task_schema,
            "handler": start_coder_task,
        },
        "coder_task_status": {
            "description": (
                "The state of a task started with start_coder_task (running, "
                "cancelling, done, tests fail, failed or cancelled), its latest progress, and "
                "once it has ended its result, in the same form run_coder_task "
                "returns. Without task_id: one line per task started on this server."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string",
                                "description": "The id start_coder_task returned"},
                    "wait_seconds": {"type": "number",
                                     "description": ("Wait up to this long for the task "
                                                     "to end before answering (default 0: "
                                                     "answer at once). Keep it below your "
                                                     "own tool-call timeout")},
                },
            },
            "annotations": {"readOnlyHint": True, "title": "Coder task status"},
            "handler": coder_task_status,
        },
        "cancel_coder_task": {
            "description": (
                "Cancel a task started with start_coder_task: no further tool call "
                "runs, and the model stops the reply it is generating, also while "
                "it is still reading the prompt. A task whose model "
                "is still loading ends once the load has finished. "
                "coder_task_status reports when it has ended and what it did."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string",
                                "description": "The id start_coder_task returned"},
                },
                "required": ["task_id"],
            },
            "handler": cancel_coder_task,
        },
    }
