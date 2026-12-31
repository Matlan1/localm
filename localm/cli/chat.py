# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn, Optional

import click
from rich.panel import Panel

from .. import card_fit, discover
from .. import config as localm_config
from ..model_manager.registry import get_operator_model_info
from ..console import show_url
from ..debuglog import native_console_paused
from ._core import console, err_console, main, _complete_model_name


def _capacity_now(engine) -> int:
    """*engine*'s context capacity in tokens after it recomputed its ceiling
    from the memory available now (``refresh_context_capacity``, when it has
    one; a failed refresh is logged at DEBUG), else ``context_capacity()``; 0
    when neither gives a positive int."""
    refresh = getattr(engine, "refresh_context_capacity", None)
    if callable(refresh):
        try:
            got = refresh()
            if isinstance(got, int) and got > 0:
                return got
        except Exception as exc:
            from ..debuglog import logger
            logger.debug("chat: context ceiling not refreshed (%s)", type(exc).__name__)
    got = engine.context_capacity()
    return got if isinstance(got, int) and got > 0 else 0


def _detached_stdio_kwargs() -> dict:
    """``subprocess.Popen`` keyword arguments for a server that outlives this
    command: its own session (POSIX) or process group with no console window
    (Windows), and no stdin/stdout/stderr shared with the caller, so a pipe the
    caller reads (``localm run ... | cat``) reaches end-of-file when this
    command exits."""
    import subprocess
    kwargs: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL}
    if sys.platform == "win32":
        kwargs["creationflags"] = (subprocess.CREATE_NO_WINDOW
                                   | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kwargs["start_new_session"] = True
    return kwargs


def _exit_model_not_found(model: str) -> NoReturn:
    """Print that *model* names no registered model and no model on disk, with
    the commands that list, download or register one, and exit 1."""
    from rich.markup import escape
    console.print(f"[red]Model not found:[/red] {escape(model)}")
    console.print("  [dim]localm list[/dim]              - downloaded models")
    console.print("  [dim]localm models[/dim]            - GGUF shortcuts")
    console.print("  [dim]localm pull owner/repo[/dim]   - download HF model")
    console.print("  [dim]localm pull name[/dim]         - download GGUF shortcut")
    console.print("  [dim]localm add <path>[/dim]        - register local file/dir")
    console.print("  [dim]localm run /full/path[/dim]    - use path directly")
    sys.exit(1)


def _attach_fallback_note(no_server: bool, attach_error: Optional[BaseException],
                          autostart_attempted: bool = False,
                          switch_note: Optional[str] = None,
                          autostart_exit: Optional[int] = None) -> Optional[str]:
    """The note to print when `localm run` is about to load the model in THIS
    process instead of attaching to a background server, so the fallback is never
    silent. None when the user opted out with --no-server (stay quiet).

    *autostart_exit*, when given, is the exit code of the auto-started server
    that exited before it came up.

    *switch_note*, when given, is returned as is: the running server was asked
    to serve the model and did not (``_serve_requested_model``).

    When an auto-start WAS launched but did not come up in time,
    ``autostart_attempted`` is True so the note acknowledges that timeout instead
    of telling the user "no server is serving this directory; start one", which
    would contradict the `Starting one in the background...` line they just
    saw."""
    if no_server:
        return None
    if switch_note is not None:
        return switch_note
    if attach_error is not None:
        return (f"Could not attach to a localm server ({attach_error}); loading "
                "the model in this process.")
    if autostart_exit is not None:
        return (f"The background server exited (code {autostart_exit}) before it "
                "came up; loading the model in this process instead. Run "
                "`localm serve` to see why it stopped.")
    if autostart_attempted:
        return ("The background server did not come up in time (~20s; a large "
                "model can take longer to load); loading the model in this "
                "process instead. Try again shortly, or start one yourself with "
                "`localm serve`.")
    return ("No localm server is serving this directory; loading the model in "
            "this process. Start one with `localm serve` so clients share a "
            "single load.")


def _serve_requested_model(base_url: str, token: Optional[str], model: str, *,
                           starting: bool = False) -> tuple[Optional[str], Optional[str]]:
    """``server_switch.serve_requested_model`` for ``localm run``: the run's
    load options (``_load_options_given``), loading in this process as the
    fallback, the switch line printed dim. Returns ``(name, None)`` with the
    name to address the server's model by, or ``(None, note)`` when MODEL is
    loaded in this process instead."""
    from rich.markup import escape

    from ..inference.server_switch import serve_requested_model
    served = serve_requested_model(
        base_url, token, model, load_options=_load_options_given(),
        in_process=True, starting=starting,
        say=lambda line: console.print(f"[dim]{escape(line)}[/dim]"))
    return served.name, served.note


def _terminal() -> bool:
    """Whether stdin and stdout are both a terminal, so a question can be asked."""
    return sys.stdin.isatty() and sys.stdout.isatty()


@dataclass(frozen=True)
class _ServerDecision:
    """The part of an attached server's routing decision the terminal shows:
    the model it suggests, why it did not use it, and the capability gaps."""

    suggested: str
    ask_reason: str = ""
    gaps: dict = field(default_factory=dict)


class _TurnRouter:
    """Picks the engine that answers each turn of ``localm run MODEL``.

    MODEL is the loaded model. A turn that needs something it does not provide
    (reading an image, a longer conversation than it was trained for) is
    answered by an installed model that has it, unless *pinned*.

    Attached to a server (*build* is None) the server routes the request
    itself; this works out the context window to ask for, so the
    conversation is not compacted when a roomier model can hold it, and when
    the server refuses a turn naming a model that could answer it, asks
    *confirm* and on yes sends the turn again naming that model
    (:meth:`chat_stream`). Loaded in
    this process, candidates are sized against what is loaded here
    (``routing_fit``): one that fits beside MODEL is loaded beside it; one that
    would unload MODEL, run on the CPU only, read its weights from disk or
    cannot be sized is used only after *confirm* (called with the decision,
    returning True for yes) agrees, and is otherwise only suggested
    (``suggestion``). Without *confirm* nothing is asked and MODEL answers."""

    def __init__(self, engine, model_name: str, *, pinned: bool, build=None,
                 known: Optional[dict] = None, confirm=None):
        self.primary = engine
        self._known = dict(known or {})
        self.model_name = model_name
        self.pinned = pinned
        self._build = build
        self._confirm = confirm
        self._engines = {model_name: engine}
        self.current = model_name
        self.min_context: Optional[int] = None
        self.last_decision = None
        self.failed_to_load: tuple = ()

    @property
    def in_process(self) -> bool:
        return self._build is not None

    @property
    def engine(self):
        """The engine of ``current``: the model this router last selected,
        unloaded when that selection's load failed."""
        return self._engines[self.current]

    def plan(self, messages: list):
        """The routing decision for a turn with *messages*, without acting on
        it. Sets ``min_context`` to the window to ask the server for when the
        decision routes for context, else None."""
        from localm.config import load_registry
        from localm.inference import capability_routing as cr
        from localm.inference.compact import COMPACT_RATIO
        from localm.model_manager import capabilities as caps
        reg = load_registry()
        trained = caps.model_context_length(self.model_name, reg=reg)
        comp = cr.compaction_context_need(messages, trained, COMPACT_RATIO)
        needs = cr.request_needs(messages, min_context=comp)
        known = dict(self._known)
        cur = self._engines.get(self.model_name)
        if cur is not None and getattr(cur, "loaded", False):
            if getattr(cur, "supports_images", False) is True:
                known[caps.VISION] = True
            if getattr(cur, "supports_audio", False) is True:
                known[caps.AUDIO] = True
        loaded = [n for n, e in self._engines.items() if getattr(e, "loaded", False)]
        fit = self._fit if self.in_process else cr.fit_resident_only(loaded)
        decision = cr.plan_route(self.model_name, needs, pinned=self.pinned,
                                 fit=fit, resident=loaded, reg=reg,
                                 current_known=known, mode=cr.configured_mode())
        self.last_decision = decision
        self.min_context = (comp if not self.pinned
                            and caps.CONTEXT_LENGTH in decision.gaps else None)
        return decision

    def _fit(self, names):
        """``routing_fit.assess`` for *names* against this process's loaded
        engines: MODEL is the user's choice, any other loaded engine is one
        routing loaded."""
        from localm.inference import http_server as hs
        from localm.inference import routing_fit
        from localm.inference.backends.llamacpp._sizing import ram_reading
        from localm.inference.capability_routing import fit_resident_only as cr_fit_resident_only
        residents = {
            n: routing_fit.Resident(name=n, hold=hs._resident_vram_hold(e),
                                    user_chosen=n == self.model_name)
            for n, e in self._engines.items() if getattr(e, "loaded", False)}
        ram_total, ram_available = ram_reading()
        build = self._build
        if build is None:
            return cr_fit_resident_only(list(residents))(names)
        return routing_fit.assess(
            names, residents=residents,
            build=lambda n: self._engines.get(n) or build(n),
            reading=hs.routing_vram_reading(), ram_available=ram_available,
            ram_total=ram_total, unload_policy=routing_fit.UNLOAD_ALWAYS)

    def engine_for(self, messages: list):
        """The engine to answer a turn with *messages*: MODEL's, or in this
        process the routed model's, loaded in its place. A routed model that
        fails to load is skipped for the next capable one, then MODEL. Each
        failure is printed; ``failed_to_load`` names the routed models MODEL
        answers in place of, else is empty. Raises what MODEL's own load raised
        when that fails too.

        A routed candidate is loaded beside MODEL; one the user agreed to
        through *confirm* is loaded after unloading every other engine."""
        decision = self.plan(messages)
        self.failed_to_load = ()
        if not self.in_process:
            return self.primary
        from rich.markup import escape
        names = list(decision.candidates or (decision.resolved,)) if decision.routed else []
        beside = bool(names)
        if not names and decision.suggested and self._confirm is not None:
            if self._confirm(decision):
                names = [decision.suggested]
        elif not names and decision.suggested:
            console.print(f"[yellow]{escape(self.suggestion() or '')}[/yellow]")
        failed = []
        for name in names:
            try:
                return self._use(name, keep_model=beside)
            except Exception as e:
                console.print(f"[yellow]Could not load {escape(name)}: "
                              f"{escape(str(e))}[/yellow]")
                failed.append(name)
        eng = self._use(self.model_name, keep_model=True)
        self.failed_to_load = tuple(failed)
        return eng

    def _use(self, name: str, *, keep_model: bool):
        """Load *name* (when it is not loaded) and make it current. A model the
        backend refuses (``preflight``) unloads nothing. Every other loaded engine
        is unloaded first, except MODEL's when *keep_model*."""
        eng = self._engines.get(name) or self._build(name)
        self._engines[name] = eng
        if not getattr(eng, "loaded", False) and callable(getattr(eng, "preflight", None)):
            eng.preflight()
        for other, e in self._engines.items():
            if other == name or (keep_model and other == self.model_name):
                continue
            if getattr(e, "loaded", False):
                e.unload()
        if not getattr(eng, "loaded", False):
            eng.load()
        self.current = name
        return eng

    def chat_stream(self, engine, messages: list, **opts):
        """``engine.chat_stream(messages, **opts)``. Attached, when *engine*
        refuses the turn with a refusal whose routing names a model that could
        answer it, :meth:`refusal_offer` asks *confirm*, and on yes the turn is
        streamed again naming that model; otherwise the refusal is raised as
        it came."""
        from localm.inference.backends.base import UnsupportedInputError
        try:
            yield from engine.chat_stream(messages, **opts)
        except (UnsupportedInputError, RuntimeError):
            other = self.refusal_offer(engine)
            if other is None:
                raise
            yield from engine.chat_stream(messages, model=other, **opts)

    def refusal_offer(self, engine) -> Optional[str]:
        """Attached and not pinned, after *engine* refused a turn: the model the
        refusal's routing (``engine.refusal_routing``: ``suggested``,
        ``ask_reason``, ``gaps``) names, when *confirm* agrees to it; else None.
        ``last_decision`` becomes the server's decision whenever *confirm* is
        asked. Nothing is asked in process, when pinned, without *confirm*, or
        when the refusal names no model."""
        if self.in_process or self.pinned or self._confirm is None:
            return None
        data = getattr(engine, "refusal_routing", None)
        if not isinstance(data, dict):
            return None
        suggested = data.get("suggested")
        if not isinstance(suggested, str) or not suggested or suggested == self.model_name:
            return None
        gaps = data.get("gaps")
        reason = data.get("ask_reason")
        decision = _ServerDecision(
            suggested=suggested, ask_reason=reason if isinstance(reason, str) else "",
            gaps=dict(gaps) if isinstance(gaps, dict) else {})
        self.last_decision = decision
        return suggested if self._confirm(decision) else None

    def suggested_model(self) -> Optional[str]:
        """The model routing suggested for the last planned turn, or None."""
        decision = self.last_decision
        return decision.suggested if decision is not None else None

    def suggestion(self) -> Optional[str]:
        """One line naming the model routing would use for the last planned
        turn and why it did not, when it suggested one; else None."""
        decision = self.last_decision
        if decision is None or not decision.suggested:
            return None
        gaps = ", ".join(sorted(decision.gaps)) or "this request"
        why = f" ({decision.ask_reason})" if decision.ask_reason else ""
        return (f"{decision.suggested} can answer this ({self.model_name} lacks {gaps}); "
                f"it was not loaded{why}. Run  localm run {decision.suggested}  to use it.")

    def ask(self, decision) -> bool:
        """Ask on the terminal whether to use ``decision.suggested`` for this
        turn; True for yes. The question names the reason it was not used on its
        own."""
        from rich.prompt import Confirm
        why = f" ({decision.ask_reason})" if decision.ask_reason else ""
        gaps = ", ".join(sorted(decision.gaps)) or "this request"
        return Confirm.ask(f"{self.model_name} lacks {gaps}. Use {decision.suggested} "
                           f"for this turn{why}?", default=False, console=console)

    def answered_by(self, engine) -> str:
        """The model that answered the last turn on *engine*."""
        if self.in_process:
            return self.current
        return getattr(engine, "answered_model", None) or self.model_name

    def note(self, engine) -> Optional[str]:
        """One line naming the model that answered and why, when it was not
        MODEL or MODEL answered in place of routed models that failed to load;
        else None."""
        answered = self.answered_by(engine)
        if not answered:
            return None
        if answered == self.model_name:
            if self.in_process and self.failed_to_load:
                return (f"answered by {answered}: could not load "
                        f"{', '.join(self.failed_to_load)}")
            return None
        gaps = sorted((self.last_decision.gaps if self.last_decision else {}) or {})
        why = {"vision": "reading images", "audio_input": "listening to audio",
               "tool_use": "structured tool calls",
               "reasoning": "reasoning",
               "context_length": "a longer conversation"}
        needs = ", ".join(why.get(g, g) for g in gaps) or "this request"
        return (f"answered by {answered}: {self.model_name} lacks {needs} "
                f"(--pin-model always answers with {self.model_name})")

    def close(self) -> None:
        """Unload every engine this router loaded besides the one the session
        opened with, which its own ``with`` block unloads."""
        for name, eng in self._engines.items():
            if eng is not self.primary and getattr(eng, "loaded", False):
                try:
                    eng.unload()
                except Exception as e:
                    from localm.debuglog import logger as _dbg
                    _dbg.warning("unloading %s after the session failed: %s", name, e)


def _build_cli_engine(name: str, *, n_ctx=None, n_gpu_layers=None, device=None,
                      mmproj=None):
    """An unloaded in-process Engine for the registered model *name*, with its
    recorded or sibling projector unless *mmproj* is given. Registry names
    only: raises ValueError when *name* is not registered or its file is
    gone."""
    from ..inference.engine import Engine
    from ..model_manager import get_model_info, get_model_mmproj
    info = get_model_info(name)
    if info is None:
        raise ValueError(f"Model not found: {name}")
    return Engine(
        str(info[0]),
        mmproj_path=mmproj or get_model_mmproj(name),
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        device=device,
        display_name=name,
    )


def _maybe_persist_cli_mmproj(model: str, mmproj: Optional[str],
                              is_registered: bool, engine) -> None:
    """Record an explicit --mmproj onto the registry entry once the backend has
    CONFIRMED supports_images or supports_audio for this load, so a later
    `localm run model` -
    including the one vision_input_guidance itself suggests - keeps seeing it
    instead of losing it the moment the flag is left off.

    Gated on is_registered, since a bare direct-path run has no entry to write
    to, and on the CONFIRMED load rather than the flag merely being present, so a
    projector that failed to load can never be recorded as working."""
    if not (mmproj and is_registered):
        return
    backend = getattr(engine, "_backend", None)
    if not (getattr(backend, "supports_images", False) is True
            or getattr(backend, "supports_audio", False) is True):
        return
    from rich.markup import escape

    from ..model_manager import persist_cli_mmproj
    note = persist_cli_mmproj(model, mmproj)
    if note:
        console.print(f"[dim]{escape(note)}[/dim]")




# ------------------------------------------------------------------ #
#  run                                                                 #
# ------------------------------------------------------------------ #

_RUN_LOAD_OPTIONS = (("ctx", "--ctx"), ("gpu_layers", "--gpu-layers"),
                     ("mmproj", "--mmproj"), ("device", "--device"))


def _load_options_given() -> list:
    """The load options of the current ``localm run`` that came from the command
    line (``--ctx``, ``--gpu-layers``, ``--mmproj``, ``--device``), as flag
    strings in that order. Empty when there is no click context."""
    from click.core import ParameterSource
    try:
        cctx = click.get_current_context()
    except RuntimeError:
        return []
    out = []
    for name, flag in _RUN_LOAD_OPTIONS:
        try:
            if cctx.get_parameter_source(name) == ParameterSource.COMMANDLINE:
                out.append(flag)
        except Exception:
            continue
    return out


@main.command()
@click.argument("model", shell_complete=_complete_model_name)
@click.option("-p", "--prompt",       default=None,  help="Single prompt (non-interactive).")
@click.option("-s", "--system",       default=None,  help="System prompt.")
@click.option("-m", "--max-tokens",   default=None,  type=int,   help="Max tokens to generate.")
@click.option("-t", "--temperature",  default=None,  type=float, help="Sampling temperature.")
@click.option("--sampler", "sampler_specs", multiple=True, metavar="NAME[=VALUE]",
              help="Switch on an optional sampler for this run (repeat for more): dry, "
                   "xtc, min_p, dynatemp, typical, top_n_sigma, mirostat, adaptive. "
                   "NAME=off switches off one saved in Settings; "
                   "dry_multiplier=1.2 sets one of its values.")
@click.option("--thinking", default=None, type=click.Choice(["on", "off", "auto"], case_sensitive=False),
              help="Whether the model thinks before it answers: on, off, or auto for what it "
                   "does by itself [default: the setting]. Only for models that can do it.")
@click.option("-c", "--ctx",          default=None,  type=int,   help="Context window (GGUF only).")
@click.option("-g", "--gpu-layers",   default=None,  type=click.IntRange(0, 1000),   help="GPU layers (GGUF only, 99=all).")
@click.option("--mmproj",             default=None,
              help="Path to a multimodal projector (mmproj) GGUF, enabling vision "
                   "on a vision-capable GGUF model. Pair with --image to attach "
                   "pictures.")
@click.option("--device",             default=None,  help="Device override (auto, cuda, cuda:N, xpu, mps or cpu). On a GGUF, cpu means no GPU offload.")
@click.option("--image", "images",   multiple=True, type=click.Path(exists=True),
              help="Local image file to include (repeat for multiple). Use with -p.")
@click.option("--audio", "audios",   multiple=True, type=click.Path(exists=True),
              help="Local audio file to include (WAV; other formats need the voice "
                   "extra). Repeat for multiple. Use with -p on a model whose "
                   "projector takes audio.")
@click.option("--debug", is_flag=True,
              help="Write a debug log (<data dir>/logs/), capture native llama.cpp "
                   "stderr, and record raw model output (with markers) in the log, "
                   "except in privacy mode (chat content is never written there).")
@click.option("--mode", default=None,
              type=click.Choice(["privacy", "log", "full"], case_sensitive=False),
              help="What is kept [default: config 'chat_mode'/'mode', else privacy]. "
                   "privacy = nothing saved automatically; "
                   "log = JSONL audit trail to <data dir>/sessions/; "
                   "full = log + markdown transcript.")
@click.option("--no-server", is_flag=True,
              help="Load the model in THIS process instead of attaching to a localm "
                   "server already serving this directory (default: attach, like the "
                   "GUI, so you do not load a second copy).")
@click.option("--pin-model", "pin_model", is_flag=True,
              help="Always answer with MODEL. Without it, a message MODEL cannot "
                   "handle (an attached image it cannot read, a longer "
                   "conversation than it was trained for) is answered by an "
                   "installed model that can, and says so.")
def run(model, prompt, system, max_tokens, temperature, sampler_specs, thinking, ctx, gpu_layers,
        mmproj, device, images, audios, debug, mode, no_server, pin_model):
    """Run a model - interactive chat or single prompt.

    \b
    MODEL can be a registered name OR a direct path:
      localm run gemma4-12b
      localm run D:\\models\\llama3.gguf
      localm run D:\\hf-models\\gemma-3-4b-it

    \b
    Image input (multimodal models):
      localm run gemma4-12b -p "What is in this photo?" --image photo.jpg
      localm run gemma4-12b -p "Compare" --image a.png --image b.png

    \b
    Audio input (models whose projector has an audio encoder):
      localm run qwen3-asr -p "Transcribe this." --audio clip.wav

    \b
    In interactive mode, attach images with the /image command:
      /image D:\\photos\\cat.jpg

    \b
    Stop a model that repeats itself:
      localm run qwen2.5-7b --sampler dry

    \b
    Pipe a prompt from stdin:
      echo "Explain RDNA2" | localm run qwen2.5-7b
    """
    from rich.markup import escape

    from .samplers import change
    given_samplers: dict = {}
    for spec in sampler_specs:
        try:
            given_samplers = change(given_samplers, spec)
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="--sampler") from e

    if debug:
        from ..debuglog import enable_debug
        log_path = enable_debug()
        console.print(f"[yellow]debug log:[/yellow] "
                      f"{escape(str(log_path)) if log_path else 'console only (the log file could not be created)'}")

    from ..audit import MODE_ENV_VAR, SessionMode, effective_mode
    if mode:
        os.environ[MODE_ENV_VAR] = mode.lower()
    _held.sweep_leftovers()
    click.get_current_context().call_on_close(card_fit.look(
        lambda text: err_console.print(text, style="yellow", markup=False), discover.gpu_choice_lines))
    session_mode = effective_mode("chat")
    if session_mode == SessionMode.PRIVACY:
        from ..readline_privacy import suppress_readline_history
        suppress_readline_history()
        if debug:
            console.print(
                "[yellow]⚠  privacy mode + --debug:[/yellow] the debug log "
                "still records operational lines (requests, timings, errors) "
                "- never raw model output or chat content, even with this "
                "flag on. Delete it after analysis if the operational detail "
                "matters to you.")
    else:
        console.print(f"[dim]session mode: {session_mode.value} "
                      f"(audit trail in <data dir>/sessions/)[/dim]")

    # A `localm pull` shortcut names the model its pull registered.
    if model:
        from ..model_manager.registry import operator_model_name
        resolved = operator_model_name(model)
        if resolved != model:
            console.print(f"[dim]{escape(model)} is the shortcut for the "
                          f"registered model {escape(resolved)}[/dim]")
            model = resolved

    # Thin client: ATTACH to the localm server already serving this directory
    # (route chat through its /v1 over HTTP) instead of loading a SECOND in-process
    # copy of the model, mirroring `localm gui`. Default is to attach when a verified
    # server exists; --no-server forces an in-process load.
    engine = None
    is_registered = False
    attach_error: Optional[BaseException] = None
    switch_note: Optional[str] = None
    if not no_server:
        from .. import instances
        from ..config import home_dir
        try:
            from ..peer_routing import attach_target_if_ours
            target = attach_target_if_ours(instances.attach_target(
                home_dir(), instances.resolve_root_dir()))
        except Exception as e:
            # Log the failure at debug level and remember it, so the in-process
            # fallback below can say WHY it did not attach.
            from localm.debuglog import logger as _dbg
            _dbg.exception("attach_target failed; falling back to in-process load")
            attach_error = e
            target = None
        if target:
            from ..auth import resolve_bearer_token
            from ..inference.http_engine import HttpEngine
            # The discovered instance's own per-instance token is only
            # meaningful in OPEN mode (it satisfies the origin guard, not
            # _enforce_request's key check). Once an owner key is configured,
            # _principal_from_token has no notion of instance tokens at all and
            # 401s every request that presents one - the CLI and the server
            # share the same data dir, so the owner key on disk is exactly the
            # credential this process is entitled to use.
            attach_token = resolve_bearer_token(target.get("token"))
            # The server answers with MODEL: it already serves it, or it is
            # switched to it. When it is not switched, MODEL loads in this
            # process below and switch_note says why.
            served, switch_note = _serve_requested_model(
                target["base_url"], attach_token, model)
            if served is not None:
                engine = HttpEngine(
                    target["base_url"], token=attach_token,
                    model=served, display_name=served,
                    pin_model=pin_model, client_id="chat",
                    session_mode=session_mode)
                # show_url(): target["base_url"] can carry a bracketed IPv6 host
                # (RFC 3986), which show_url()'s own docstring documents.
                console.print(
                    f"[dim]connected to the localm server at "
                    f"{show_url(target['base_url'])} (no second model load)[/dim]")
            _dropped = _load_options_given() if served is not None else []
            if _dropped:
                console.print(
                    f"[yellow]Not applied to the running server: "
                    f"{', '.join(_dropped)}.[/yellow] [dim]It keeps its own "
                    f"settings; re-run with [bold]--no-server[/bold] to load "
                    f"{escape(model or 'the model')} in this process with them."
                    f"[/dim]")

    autostart_attempted = False
    autostart_exit: Optional[int] = None
    if engine is None and not no_server and switch_note is None:
        # A server is started only for a model this process can resolve: one it
        # cannot resolve fails here, not after the server exits.
        from ..model_manager import registry as _registry
        if model and _registry.get_operator_model_info(model) is None:
            _exit_model_not_found(model)
        autostart_attempted = True
        console.print("[dim]No server running. Starting one in the background...[/dim]")
        import subprocess
        import time
        
        from localm import selfcmd
        cmd = selfcmd.argv("gui", "--no-browser", "--api-mode")
        # Use no_model if no model was provided, else pass it
        if not model:
            cmd.append("--no-model")
        else:
            cmd.append(model)
        
        if ctx is not None: cmd.extend(["-c", str(ctx)])
        if gpu_layers is not None: cmd.extend(["-g", str(gpu_layers)])
        if mmproj: cmd.extend(["--mmproj", mmproj])
        if device: cmd.extend(["--device", device])
        
        kwargs = {}
        env = os.environ.copy()
        env["LOCALM_OWN_CONSOLE"] = "1"
        kwargs["env"] = env
        kwargs.update(_detached_stdio_kwargs())

        try:
            child = subprocess.Popen(cmd, **kwargs)
            # Poll for the server to come up, until the child exits
            for _ in range(40):
                time.sleep(0.5)
                target = instances.attach_target(home_dir(), instances.resolve_root_dir())
                from ..peer_routing import attach_target_if_ours
                target = attach_target_if_ours(target)
                if target:
                    from ..auth import resolve_bearer_token
                    from ..inference.http_engine import HttpEngine
                    _token = resolve_bearer_token(target.get("token"))
                    # Addresses the model by the name the server reports for it.
                    _served, switch_note = _serve_requested_model(
                        target["base_url"], _token, model, starting=True)
                    if _served is None:
                        break
                    engine = HttpEngine(
                        target["base_url"],
                        token=_token,
                        model=_served, display_name=_served,
                        pin_model=pin_model,
                        client_id="chat", session_mode=session_mode)
                    console.print(f"[dim]connected to newly started server at "
                                  f"{show_url(target['base_url'])}[/dim]")
                    break
                autostart_exit = child.poll()
                if autostart_exit is not None:
                    break
        except Exception as e:
            attach_error = e

    if engine is None:
        _note = _attach_fallback_note(no_server, attach_error, autostart_attempted,
                                      switch_note=switch_note,
                                      autostart_exit=autostart_exit)
        if _note:
            console.print(f"[dim]{escape(_note)}[/dim]")
        # A registered name or a path on disk (`localm run /full/path`).
        info = get_operator_model_info(model)
        if info is None:
            _exit_model_not_found(model)

        model_path, _display_hint = info
        from .models import offer_conversion
        model, model_path = offer_conversion(model, model_path)

        from ..inference.engine import Engine
        from ..model_manager.registry import chat_load_refusal, get_operator_model_mmproj
        from localm.model_manager import load_registry as _reg

        from rich.markup import escape
        refusal = chat_load_refusal(model, _reg())
        if refusal is not None:
            console.print(f"[red]{escape(refusal)}[/red]")
            sys.exit(1)

        # Priority: registered alias > Ollama manifest hint > engine auto-derive
        is_registered = model in _reg()
        if is_registered:
            display_name = model
        else:
            display_name = _display_hint  # None or Ollama suggested name

        # An explicit --mmproj always wins; otherwise fall back to the model's
        # own recorded/sibling projector, or a pulled vision GGUF run straight
        # from the CLI (no --mmproj flag given) silently loses image support.
        mmproj_path = mmproj or get_operator_model_mmproj(model)

        engine = Engine(
            str(model_path),
            mmproj_path=mmproj_path,
            n_ctx=ctx,
            n_gpu_layers=gpu_layers,
            device=device,
            display_name=display_name,
        )
        router = _TurnRouter(
            engine, model, pinned=pin_model,
            build=lambda name: _build_cli_engine(
                name, n_gpu_layers=gpu_layers, device=device),
            known=_projector_known(mmproj_path))
    else:
        router = _TurnRouter(engine, getattr(engine, "_model", None) or model,
                             pinned=pin_model)
    if _terminal():
        router._confirm = router.ask

    cfg = localm_config.load_config()
    # settings_schema calls chat_system_prompt 'the system prompt every new chat
    # starts with', with a chat's own System field overriding it. --system is that
    # override here, so a run without one inherits the setting. Without this the
    # setting reached the web GUI only and did nothing on the command line.
    if system is None:
        system = (cfg.get("chat_system_prompt") or "").strip() or None
    gen_opts = {
        "max_tokens":     max_tokens  if max_tokens  is not None else cfg["max_tokens"],
        "temperature":    temperature if temperature is not None else cfg["temperature"],
        "top_p":          cfg["top_p"],
        "top_k":          cfg["top_k"],
        "repeat_penalty": cfg["repeat_penalty"],
        "samplers":       given_samplers,
        "thinking":       thinking,
    }

    # Accept piped stdin as the prompt
    if not sys.stdin.isatty() and prompt is None:
        prompt = sys.stdin.read().strip()

    from ..audit import make_session_recording
    audit, transcript = make_session_recording(session_mode, label="chat")

    if prompt is not None and router.in_process:
        # A single prompt is known before anything loads: when it routes, the
        # routed model is the only one loaded.
        _first = []
        if system:
            _first.append({"role": "system", "content": system})
        _first.append(_build_user_message(prompt, list(images), list(audios)))
        _decision = router.plan(_first)
        if _decision.routed or _decision.suggested:
            engine = router.engine_for(_first)
            if router.current != model:
                is_registered = False
            _routed_note = router.note(engine)
        else:
            _routed_note = None
    else:
        _routed_note = None

    try:
        with engine:
            _maybe_persist_cli_mmproj(model, mmproj, is_registered, engine)
            if router.in_process and is_registered:
                from localm.model_manager.start_model import note_loaded
                note_loaded(model)
            if prompt is not None:
                messages = []
                if system:
                    messages.append({"role": "system", "content": system})
                messages.append(_build_user_message(prompt, list(images), list(audios)))
                audit.user(prompt)
                stream_opts = dict(gen_opts)
                if not router.in_process:
                    router.plan(messages)
                    if router.min_context:
                        stream_opts["min_context"] = router.min_context
                response = _stream_once(engine, messages, suggested=router.suggested_model(),
                                        router=router, **stream_opts)
                note = _routed_note or router.note(engine)
                if note and response:
                    console.print(f"[dim]({escape(note)})[/dim]")
                # The JSONL audit log is an INTERNAL consumer (see
                # textnorm.strip_think's docstring), so it gets the visible
                # answer only, not the raw <think> scratchpad - matching what
                # transcript.exchange does via its own split_think() call.
                from ..textnorm import strip_think
                audit.llm(strip_think(response))
                if transcript:
                    transcript.exchange(prompt, response)
            else:
                _interactive(engine, system, gen_opts, images=list(images),
                             audios=list(audios),
                             audit=audit, transcript=transcript, router=router)
    finally:
        router.close()
        audit.close()




_INTERRUPTED_MARK = "\n\n[reply cut off: the user stopped it with Ctrl+C]"


def _withdraw(messages: list, msg: dict) -> None:
    """Remove the unanswered turn *msg* from the end of *messages* and say so."""
    if messages and messages[-1] is msg:
        messages.pop()
        console.print("[dim](that message was withdrawn from the conversation; "
                      "you can keep chatting)[/dim]")


def _build_user_message(text: str, image_paths: list,
                        audio_paths: Optional[list] = None) -> dict:
    """Build a user message dict, embedding local images as base64 data-URIs and
    local audio files as ``input_audio`` parts."""
    if not image_paths and not audio_paths:
        return {"role": "user", "content": text}

    parts: list = []
    for path in image_paths:
        parts.append({
            "type": "image_url",
            "image_url": {"url": _file_to_data_uri(path)},
        })
    for path in audio_paths or ():
        parts.append({"type": "input_audio", "input_audio": _file_to_input_audio(path)})
    if text:
        parts.append({"type": "text", "text": text})
    return {"role": "user", "content": parts}


def _file_to_input_audio(path: str) -> dict:
    """Read a local audio file into an ``input_audio`` payload: base64 data and
    a format named after the file's extension (``"wav"`` when it has none)."""
    import base64
    p = Path(path)
    fmt = p.suffix.lower().lstrip(".") or "wav"
    return {"data": base64.b64encode(p.read_bytes()).decode(), "format": fmt}


def _projector_known(mmproj_path: Optional[str]) -> Optional[dict]:
    """The capabilities the projector at *mmproj_path* confirms for routing:
    vision and audio input as its header records them, vision alone when the
    header cannot be read, None without a projector."""
    if not mmproj_path:
        return None
    from localm.model_manager import capabilities as caps
    from localm.model_manager import gguf_mmproj_modalities
    modalities = gguf_mmproj_modalities(Path(mmproj_path))
    if modalities is None:
        return {caps.VISION: True}
    known = {}
    if modalities["vision"]:
        known[caps.VISION] = True
    if modalities["audio"]:
        known[caps.AUDIO] = True
    return known or None


def _input_refusal_text(engine, messages: list, exc: Exception, *,
                        suggested: Optional[str] = None) -> str:
    """What to tell the user when *engine* refused *messages* with the
    ``UnsupportedInputError`` *exc*: the error itself for an audio clip that
    could not be used, or for audio a model that takes audio could not process;
    audio guidance when the message carries audio the model cannot take;
    otherwise vision guidance."""
    from localm.inference.backends.base import (
        AudioInputError, messages_contain_audio, messages_contain_image)
    from localm.model_manager import audio_input_guidance, vision_input_guidance
    backend = getattr(engine, "_backend", None)
    has_projector = bool(getattr(backend, "mmproj_path", None))
    sees = getattr(engine, "supports_images", False) is True
    hears = getattr(engine, "supports_audio", False) is True
    has_audio = messages_contain_audio(messages)
    has_image = messages_contain_image(messages)
    if isinstance(exc, AudioInputError) or (
            (hears or not has_audio) and (sees or not has_image)):
        return str(exc)
    if has_audio and not hears:
        return audio_input_guidance(projector_failed=has_projector and not sees,
                                    suggested=suggested)
    return vision_input_guidance(
        mmproj_failed=has_projector and not hears,
        active_model_path=getattr(backend, "model_path", None),
        audio_only=hears and has_projector, suggested=suggested)




def _file_to_data_uri(path: str) -> str:
    """Read a local image file and return a base64 data-URI."""
    import base64
    import mimetypes
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"data:{mime};base64,{b64}"




class _ThinkPrinter:
    """Stream a reply to stdout, dimming the model's ``<think>`` reasoning so it
    reads as an aside rather than raw ``<think>`` tags inline with the answer.
    The full raw text (tags included) is still returned by the caller for the
    audit/transcript, which separate it themselves.

    Streaming here is APPEND-ONLY plain ``print`` plus SGR styling (dim/colour):
    no alternate screen, no cursor repositioning, no spinner/Live region and no
    ``\\r`` redraw. The terminal emulator therefore owns scrolling, so a user who
    scrolls up to re-read mid-stream keeps their position while output continues
    to append below."""

    def __init__(self) -> None:
        import sys as _sys
        from localm.textnorm import ThinkSplitter
        from localm.console import strip_controls
        tty = _sys.stdout.isatty()
        self._dim, self._reset = ("\033[2m", "\033[22m") if tty else ("", "")
        self._clean = strip_controls if tty else str
        self._think = ThinkSplitter()
        self._head = ""
        self._head_done = False

    def _answer(self, content: str, final: bool = False) -> str:
        """*content* without a Qwen3-ASR transcript header. The reply's opening
        is held back while it can still turn into ``language <name><asr_text>``."""
        if self._head_done:
            return content
        from localm.textnorm import ASR_MARKER, strip_asr_header
        self._head += content
        head = self._head
        if ASR_MARKER not in head and not final and len(head) < 64 and (
                "language ".startswith(head) or head.startswith("language ")):
            return ""
        self._head_done = True
        self._head = ""
        return strip_asr_header(head)

    def _emit(self, content: str, reasoning: str, final: bool = False) -> None:
        if reasoning:
            print(f"{self._dim}{self._clean(reasoning)}{self._reset}", end="", flush=True)
        content = self._answer(content, final)
        if content:
            print(self._clean(content), end="", flush=True)

    def feed(self, token: str) -> None:
        self._emit(*self._think.feed(token))

    def flush(self) -> None:
        self._emit(*self._think.flush(), final=True)




class _StatusLines:
    """What the model is doing before it answers, for the terminal: each new
    status as one dim line on stderr until the first token, the vision CPU
    fallback warning in yellow whenever it comes, and so the notice that the
    context could not grow (``window_short``) after the first token.
    *before_first* runs once,
    just before the first token is printed."""

    def __init__(self, before_first=None) -> None:
        self._before_first = before_first
        self._started = False
        self._last: Optional[str] = None

    def status(self, text: str) -> None:
        from rich.markup import escape
        from localm.inference.backends.base import VISION_CPU_FALLBACK_STATUS
        from localm.inference.protocol import status_code_of
        if (text == VISION_CPU_FALLBACK_STATUS
                or (self._started and status_code_of(text) == "window_short")):
            err_console.print(f"\n[yellow]{escape(text)}[/yellow]")
            return
        if self._started or not text or text == self._last:
            return
        self._last = text
        err_console.print(f"[dim]{escape(text)}[/dim]")

    def first_token(self) -> None:
        if not self._started:
            self._started = True
            if self._before_first is not None:
                self._before_first()


# A floor on plausible per-token decode time (mirrors http_server.py's
# _MIN_SEC_PER_TOKEN - kept local rather than imported, so this module does not
# pull in the HTTP server's FastAPI/uvicorn import surface for a single
# constant). first_at is a SINGLE sample: if the GPU scheduler delays the first
# token under contention and then delivers the rest in an uncontended burst, the
# decode window shrinks toward zero and the rate runs to tens of thousands of
# tok/s even though every timestamp is real. 1ms/token (a 1000 tok/s ceiling) is
# generous for single-stream autoregressive decode, which is memory-bandwidth-
# bound at a full weight read per token. Below it, the rate is omitted rather
# than printed.
_MIN_SEC_PER_TOKEN = 0.001


def _perf_line(n_tokens: int, t0: float, first_at: Optional[float],
               end: float) -> Optional[str]:
    """One-line perf readout for the REPL, or None when there is nothing worth
    showing. tok/s is computed over the DECODE window only (first token -> end);
    the model-load + prompt-prefill time (the wait before the first token) is shown
    separately as `load` rather than folded into the rate, which would make the
    first call after a load read around 100x too slow.

    Matches the server's _tokens_per_sec and the `localm bench` convention: tok/s
    measures pure generation after the first token. tok/s is omitted for a single
    token (no decode interval to time) or an implausibly short decode window (see
    _MIN_SEC_PER_TOKEN)."""
    total = end - t0
    if first_at is None or total <= 0.5:
        return None
    load = first_at - t0          # model load + prompt prefill (TTFT)
    gen = end - first_at          # decode window
    plausible = n_tokens >= 2 and gen >= n_tokens * _MIN_SEC_PER_TOKEN
    rate = f"{n_tokens / gen:.1f} tok/s  " if plausible else ""
    # Show the load/gen split only when the load is a meaningful slice (a cold
    # start); a warm call's sub-100ms prefill keeps the single-time form.
    if load >= 0.1:
        return f"{n_tokens} tokens  {rate}(load {load:.1f}s, gen {gen:.1f}s)"
    return f"{n_tokens} tokens  {rate}({gen:.1f}s)"


def _collect_summary(engine, messages: list, max_tokens: int) -> str:
    """The text of a compaction-summary generation, with native log lines kept
    off the terminal."""
    with native_console_paused():
        return "".join(engine.chat_stream(messages, max_tokens=max_tokens,
                                          temperature=0.3, thinking=False))


def _log_worker_death(exc: BaseException) -> None:
    """Log the first line of a ``WorkerDiedError`` (the worker exit reason) at
    INFO so a bug report's ring buffer carries it without a second console
    line; any other exception is left alone. Never raises."""
    from localm.inference.backends.base import WorkerDiedError
    if isinstance(exc, WorkerDiedError):
        from localm.debuglog import logger as _dbg
        _dbg.info("generation worker died: %s",
                  (str(exc).splitlines() or [""])[0])


def _stream_once(engine, messages: list, *, suggested: Optional[str] = None,
                 router=None, **kwargs) -> str:
    """Stream response to stdout, print tok/s on completion, and return the full text.
    *suggested* (the model capability routing suggests) is named first in the
    guidance printed when the engine refuses an image or audio clip. With
    *router* the reply streams through ``router.chat_stream``."""
    import time as _time
    from rich.markup import escape

    from .samplers import reported, turn_options, unused_line
    from localm.inference.backends.base import (
        ChatTemplateMissingError,
        ContextCapacityExceededError,
        ImageDecodeUnavailable,
        UnsupportedInputError,
    )
    parts: list[str] = []
    printer = _ThinkPrinter()
    t0 = _time.monotonic()
    first_at: Optional[float] = None
    given = kwargs.get("samplers") or {}
    chosen_thinking = kwargs.get("thinking")
    stream_kwargs, before = turn_options(kwargs, engine)
    status_lines = _StatusLines()
    if "on_status" not in stream_kwargs:
        stream_kwargs["on_status"] = status_lines.status
    try:
        with native_console_paused():
            stream = (router.chat_stream(engine, messages, **stream_kwargs)
                      if router is not None else engine.chat_stream(messages, **stream_kwargs))
            for token in stream:
                if first_at is None:
                    first_at = _time.monotonic()
                    status_lines.first_token()
                parts.append(token)
                printer.feed(token)
        printer.flush()
    except ImageDecodeUnavailable as e:
        # BEFORE the UnsupportedInputError arm below, which DISCARDS the message
        # and prints vision-capability guidance in its place. On this path the
        # model is vision-capable and the picture is fine, the environment simply
        # has no image decoder, so "pick or download a vision model" would send
        # the user after a problem they do not have. This arm keeps the real
        # message, which names the missing library and the fix.
        console.print(f"\n[red]{escape(str(e))}[/red]")
        return ""
    except ChatTemplateMissingError as e:
        console.print(f"\n[red]{escape(str(e))}[/red]")
        sys.exit(1)
    except UnsupportedInputError as e:
        # Capability-aware guidance instead of a flat "can't do that": name a
        # model this install has that can take the input, or how to get one.
        guidance = _input_refusal_text(
            engine, messages, e,
            suggested=router.suggested_model() if router is not None else suggested)
        console.print(f"\n[yellow]{escape(guidance)}[/yellow]")
        return ""
    except RuntimeError as e:
        # An attached server returned an error (no model loaded, unreachable, ...).
        # Surface it cleanly instead of a traceback (the interactive path already
        # catches Exception; this is the single-prompt path).
        _log_worker_death(e)
        console.print(f"\n[red]{escape(str(e))}[/red]")
        sys.exit(1)
    except ContextCapacityExceededError as e:
        console.print(f"\n[red]{escape(str(e))}[/red]")
        sys.exit(1)
    end = _time.monotonic()
    print()
    full = "".join(parts)
    if full:
        line = _perf_line(engine.count_tokens(full), t0, first_at, end)
        if line:
            console.print(f"[dim]{line}[/dim]")
        _say_repeated(engine)
        unused = unused_line(reported(engine, before, given))
        if unused:
            console.print(f"[dim]({escape(unused)})[/dim]")
        from .thinking import ended, in_force, note as thinking_note
        said = thinking_note({}, in_force(engine, chosen_thinking), full, _answered_by(router, engine),
                             finished=ended(engine))
        if said:
            console.print(f"[dim]({escape(said)})[/dim]")
    return full


def _repeated(engine) -> bool:
    """True when the last reply of *engine* was ended because it only repeated itself."""
    return getattr(engine, "last_repeating", False) is True


def _say_repeated(engine) -> None:
    """Print the line under a reply that was ended because it only repeated itself."""
    if _repeated(engine):
        from localm.inference.protocol import REPEATED_NOTE
        console.print(f"[dim]({REPEATED_NOTE})[/dim]")


def _answered_by(router, engine) -> str:
    """The name of the model that gave the last reply."""
    return (router.answered_by(engine) if router is not None else None) or engine.display_name




def _record_failed_turn(audit, transcript, user_input: str, partial: str,
                        exc: BaseException) -> None:
    """Record a turn whose generation failed, the way the server does: the
    partial text plus an ``[inference error: ...]`` line in the audit log with
    a ``finish_reason`` notice of ``error``, and in the transcript with a
    trailing ``[finish_reason: error]``. Best-effort; never raises."""
    from localm.pathscrub import scrub_paths
    reply = f"{partial}\n[inference error: {scrub_paths(str(exc))}]"
    try:
        if audit:
            audit.llm(reply)
            audit.notice("finish_reason", "error")
        if transcript:
            transcript.exchange(user_input, f"{reply}\n\n[finish_reason: error]")
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.warning("audit/transcript write failed: %s; this turn was not recorded", e)


def _interactive(engine, system_prompt: Optional[str], gen_opts: dict,
                 audit=None, transcript=None, router=None,
                 images: Optional[list] = None,
                 audios: Optional[list] = None) -> None:  # noqa: C901
    from rich.markup import escape
    from .samplers import reported, turn_options, unused_line
    from localm.inference.backends.base import (ImageDecodeUnavailable,
                                                UnsupportedInputError)
    sampler_report: dict = {}
    said_unused: Optional[str] = None
    told_thinking: dict = {}
    if router is None:
        router = _TurnRouter(engine, engine.display_name, pinned=True)

    console.print(Panel(
        f"[bold cyan]localm[/bold cyan] - {escape(engine.display_name)}\n"
        "[dim]Ctrl+C or [bold]/exit[/bold] to quit  ·  "
        "[bold]/clear[/bold] history  ·  [bold]/image <path>[/bold] attach image  ·  "
        "[bold]/help[/bold][/dim]",
        border_style="dim cyan",
        padding=(0, 1),
    ))

    messages: list = []
    pending_images: list = list(images or ())   # image paths queued for the next user message
    pending_audio: list = list(audios or ())     # audio paths queued for the next user message

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
        console.print(f"[dim]system: {escape(system_prompt)}[/dim]\n")

    while True:
        img_hint = f" [dim][{len(pending_images)} image(s) queued][/dim]" if pending_images else ""
        if pending_audio:
            img_hint += f" [dim][{len(pending_audio)} audio clip(s) queued][/dim]"
        card_fit.say_found()
        try:
            user_input = console.input(f"\n[bold green]You[/bold green]{img_hint}: ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye.[/dim]")
            break

        if not user_input:
            continue

        # Catch bare-word exits typed without the leading slash
        if user_input.lower() in ("exit", "quit", "q", "bye"):
            console.print("[dim]Bye.[/dim]")
            break

        if user_input.startswith("/"):
            stop = _handle_command(user_input, messages, gen_opts, pending_images,
                                   engine=engine, sampler_report=sampler_report)
            if stop:
                break
            continue

        msg = _build_user_message(user_input, pending_images, pending_audio)
        pending_images.clear()
        pending_audio.clear()
        messages.append(msg)
        if audit:
            audit.user(user_input)

        # The engine that answers this turn: MODEL's, or one that has what the
        # turn needs (see _TurnRouter). After a failed load it is the router's
        # current engine.
        try:
            engine = router.engine_for(messages)
        except Exception as e:
            engine = router.engine
            console.print(f"\n[red]Could not load {escape(router.model_name)}: "
                          f"{escape(str(e))}[/red]")
            if messages and messages[-1] is msg:
                messages.pop()
            continue

        # Seamless compaction: summarise older turns before the history
        # collides with the context ceiling. Never fails - keeps a digest of the
        # removed turns when summarisation is unavailable.
        from ..inference.compact import maybe_compact
        # Budget against the LOADED model's RESOLVED ceiling (VRAM-derived under
        # ctx_auto), not the static config n_ctx_max, which both over-compacts a
        # small-window model and under-protects a large one. Fall back to the
        # config only when the engine cannot report a capacity (not loaded).
        configured = localm_config.load_config().get("n_ctx_max", 16384)
        limit = _capacity_now(engine) or (configured if isinstance(configured, int) else 0)
        if router.min_context and not router.in_process:
            # Attached, a turn routed for context is sent whole, with
            # min_context naming the window it needs.
            compacted_msgs, did_compact = messages, False
        else:
            compacted_msgs, did_compact = maybe_compact(
                messages,
                limit_tokens=limit,
                count_tokens=engine.count_tokens,
                on_compact=lambda: console.print(
                    "[dim]Compacting the conversation to free context...[/dim]"),
                generate=lambda m, max_tok, engine=engine: _collect_summary(
                    engine, m, max_tok),
            )
        if did_compact:
            messages[:] = compacted_msgs
            console.print("[dim](older conversation summarised to free context)[/dim]")

        console.print()

        parts: list[str] = []
        printer = _ThinkPrinter()
        import time as _time
        t0 = _time.monotonic()
        first_at: Optional[float] = None
        interactive_opts, before = turn_options(gen_opts, engine)
        if router.min_context and not router.in_process:
            interactive_opts["min_context"] = router.min_context
        status_lines = _StatusLines(before_first=lambda: console.print(
            "[bold blue]Assistant[/bold blue]: ", end=""))
        if "on_status" not in interactive_opts:
            interactive_opts["on_status"] = status_lines.status
        interrupted = False
        try:
            with native_console_paused():
                follow = getattr(engine, "follow_choice", None)
                if callable(follow):
                    follow()
                for token in router.chat_stream(engine, messages, **interactive_opts):
                    if first_at is None:
                        first_at = _time.monotonic()
                        status_lines.first_token()
                    parts.append(token)
                    printer.feed(token)
            printer.flush()
        except KeyboardInterrupt:
            printer.flush()
            interrupted = True
            console.print("\n[dim](interrupted)[/dim]")
        except ImageDecodeUnavailable as e:
            # The model can read images but this environment cannot decode
            # them. The message is withdrawn from the conversation.
            console.print(f"\n[red]{escape(str(e))}[/red]")
            _withdraw(messages, msg)
            continue
        except UnsupportedInputError as e:
            # The answering model cannot take the attached image or audio. The
            # message is withdrawn from the conversation.
            console.print("\n[yellow]" + escape(_input_refusal_text(
                engine, messages, e, suggested=router.suggested_model())) + "[/yellow]")
            _withdraw(messages, msg)
            continue
        except Exception as e:
            _log_worker_death(e)
            console.print(f"\n[red]Inference error: {escape(str(e))}[/red]")
            _record_failed_turn(audit, transcript, user_input, "".join(parts), e)
            # The failed message is withdrawn so the next one is not sent after
            # an unanswered turn.
            if messages and messages[-1] is msg:
                messages.pop()
            continue

        response = "".join(parts)
        if interrupted and not parts:
            _withdraw(messages, msg)
            continue
        end = _time.monotonic()
        print()
        if parts and not interrupted:
            line = _perf_line(engine.count_tokens(response), t0, first_at, end)
            if line:
                console.print(f"[dim]{line}[/dim]")
            _say_repeated(engine)
            note = router.note(engine)
            if note:
                console.print(f"[dim]({escape(note)})[/dim]")
            sampler_report.clear()
            sampler_report.update(reported(engine, before, gen_opts.get("samplers") or {}))
            unused = unused_line(sampler_report)
            if unused and unused != said_unused:
                console.print(f"[dim]({escape(unused)}; /sampler shows all)[/dim]")
            said_unused = unused
        if response:
            from .thinking import ended, in_force, note as thinking_note
            said = thinking_note(told_thinking, in_force(engine, gen_opts.get("thinking")), response,
                                 _answered_by(router, engine), finished=not interrupted and ended(engine))
            if said:
                console.print(f"[dim]({escape(said)})[/dim]")
            # Resend and log only the visible answer, never the raw <think>
            # scratchpad (textnorm.strip_think's docstring: "the one helper every
            # INTERNAL consumer of model output must run before storing").
            # transcript.exchange is exempt - it splits `response` itself and
            # keeps the reasoning in a collapsed block.
            from ..textnorm import first_round, strip_think
            visible = strip_think(response)
            if not interrupted and _repeated(engine):
                visible = first_round(visible)
            if interrupted:
                visible = f"{visible}{_INTERRUPTED_MARK}"
                response = f"{response}{_INTERRUPTED_MARK}"
            messages.append({"role": "assistant", "content": visible})
            if audit:
                audit.llm(visible)
            if transcript:
                transcript.exchange(user_input, response)




# The REPL media-generation commands (/generate-image, /generate-music,
# /generate-video) share one shape: the plugin's backend facade
# (``generate_media``) makes sure the backend is available, unloads the chat
# model to free VRAM, generates one file into <home>/<subdir> and releases the
# backend's VRAM. Only the output subdir/extension and the argument label
# differ, so the three paths are table-driven to stay identical.
# The gallery directory names come from localm.media.paths, which is also what
# the image/music/video plugins and the input_image confinement policy use. One
# list, not a duplicated set of literals here: it decides which directories an
# img2img input may be read from.
from ..media import held as _held  # noqa: E402
from ..media import paths as _media_paths  # noqa: E402


_MEDIA_REPL = {
    "generate-image": {
        "subdir": _media_paths.IMAGE_DIR_NAME, "ext": ".png", "arg": "prompt",
        "plugin": "image",
    },
    "generate-music": {
        "subdir": _media_paths.MUSIC_DIR_NAME, "ext": ".flac", "arg": "tags",
        "plugin": "music",
    },
    "generate-video": {
        "subdir": _media_paths.VIDEO_DIR_NAME, "ext": ".mp4", "arg": "prompt",
        "plugin": "video",
    },
}


def _cmd_generate_media(label: str, arg: str, engine, console, home_dir) -> None:
    """REPL /generate-image|/generate-music|/generate-video: generate one media
    file via the plugin's configured backend, unloading the chat model first to
    free VRAM. console + home_dir are passed in so a caller that resolved the
    (monkeypatchable) localm.cli.console / localm.cli.HOME_DIR is honoured here."""
    from rich.markup import escape

    spec = _MEDIA_REPL[label]
    if engine is None:
        console.print(f"[dim]/{label} not available in this mode[/dim]")
        return
    if not arg:
        console.print(f"[dim]Usage: /{label} <{spec['arg']}>[/dim]")
        return
    from ..audit import SessionMode, effective_mode, privacy_keeps
    from ..plugins.lookup import PluginUnavailable, plugin_api
    from ..storekit import timed_name
    try:
        media_backend = plugin_api(spec["plugin"], "backend")
    except PluginUnavailable as e:
        console.print(f"[yellow]{escape(str(e))}[/yellow]")
        return
    name = timed_name("", f"_cli{spec['ext']}")

    def _unload_chat() -> None:
        console.print("[dim]Freeing VRAM (chat model unloads, "
                      "reloads on your next message)...[/dim]")
        engine.unload()

    is_privacy = effective_mode("chat") == SessionMode.PRIVACY
    kept = not is_privacy or privacy_keeps("media")
    try:
        out_dir = home_dir / spec["subdir"] if kept else _held.folder(spec["plugin"])
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        console.print(f"[red]Cannot use the output folder: {escape(str(e))}[/red]")
        return
    ok, message, path = media_backend.generate_media(
        arg, out_dir / name, before_generate=_unload_chat,
        on_progress=lambda t: console.print(f"[dim]{escape(str(t))}[/dim]"),
        write_sidecar=not is_privacy, privacy=is_privacy)
    console.print(escape(message))
    if ok and not kept:
        _held.set_owner(spec["plugin"], path.name, None)
        console.print("[dim]Privacy mode: not kept. It is removed when this chat ends; "
                      "/save-media \\[file] keeps a copy.[/dim]")


def _cmd_save_media(arg: str, console) -> None:
    """REPL /save-media: copy the newest file this chat generated and holds
    (privacy mode) to *arg*, or under its own name, confined to the cwd. An
    existing file is not replaced."""
    from rich.markup import escape

    newest = [p for kind in _held.KINDS for p in _held.files(kind)[:1]]
    if not newest:
        console.print("[dim]Nothing to save: this chat holds no generated media.[/dim]")
        return
    source = max(newest, key=lambda p: p.stat().st_mtime)
    target = _confined_to_cwd(arg or source.name, console)
    if target is None:
        return
    if not target.suffix:
        target = target.with_suffix(source.suffix)
    if target.exists():
        console.print(f"[red]Already exists: {escape(str(target))}[/red]", soft_wrap=True)
        return
    try:
        _held.save_copy(source, target)
    except OSError as e:
        console.print(f"[red]Save failed: {escape(str(e))}[/red]", soft_wrap=True)
        return
    console.print(f"[green]✓[/green] Saved: {escape(str(target))}", soft_wrap=True)


def _cmd_generate_image(cmd: str, arg: str, engine, console, home_dir) -> None:
    """REPL /generate-image (and the /imagine alias): generate one image via the
    configured image backend. Thin wrapper over the shared media path that
    keeps the /imagine rename notice."""
    if cmd == "imagine":
        console.print("[dim]/imagine was renamed to /generate-image[/dim]")
    _cmd_generate_media("generate-image", arg, engine, console, home_dir)


def _confined_to_cwd(target: str, console) -> Optional[Path]:
    """*target* resolved inside the current directory, or None after printing why
    it is refused (outside it, or not a valid path)."""
    from rich.markup import escape

    cwd = Path.cwd().resolve()
    try:
        resolved = (cwd / target).resolve()
    except (OSError, ValueError) as e:
        console.print(f"[red]Invalid save path: {escape(str(e))}[/red]", soft_wrap=True)
        return None
    if resolved == cwd or cwd not in resolved.parents:
        console.print(
            f"[red]Refusing to save outside the current directory:[/red] "
            f"{escape(target)}\n[dim]Use a path inside {escape(str(cwd))}[/dim]",
            soft_wrap=True,
        )
        return None
    return resolved


def _cmd_save(arg: str, messages: list, console) -> None:
    """REPL /save: write the conversation to JSON, confined to the cwd."""
    resolved = _confined_to_cwd(arg or "chat.json", console)
    if resolved is not None:
        _save_chat(messages, str(resolved))


def _handle_command(
    raw: str,
    messages: list,
    gen_opts: dict,
    pending_images: Optional[list] = None,
    engine=None,
    sampler_report: Optional[dict] = None,
) -> bool:
    """Handle a /command. Returns True if the session should exit."""
    from rich.markup import escape

    # Resolve console + HOME_DIR from the package at call time so tests that
    # monkeypatch localm.cli.console / localm.cli.HOME_DIR affect this call site.
    from localm import cli as _cli
    console = _cli.console
    HOME_DIR = _cli.HOME_DIR
    parts = raw[1:].split(" ", 1)
    cmd  = parts[0].lower()
    arg  = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("exit", "quit", "q", "bye"):
        console.print("[dim]Bye.[/dim]")
        return True
    elif cmd in ("generate-image", "imagine"):
        _cmd_generate_image(cmd, arg, engine, console, HOME_DIR)
    elif cmd == "generate-music":
        _cmd_generate_media("generate-music", arg, engine, console, HOME_DIR)
    elif cmd == "generate-video":
        _cmd_generate_media("generate-video", arg, engine, console, HOME_DIR)
    elif cmd == "compact":
        if engine is None:
            console.print("[dim]/compact not available in this mode[/dim]")
        else:
            from ..inference.compact import compact_messages, compactable
            if compactable(messages):
                console.print("[dim]Compacting the conversation...[/dim]")
            new_messages, changed = compact_messages(
                messages,
                generate=lambda m, max_tok: _collect_summary(engine, m, max_tok),
                limit_tokens=_capacity_now(engine),
                count_tokens=engine.count_tokens,
            )
            if changed:
                messages[:] = new_messages
                console.print("[dim]Older conversation summarised.[/dim]")
            else:
                console.print("[dim]Nothing to compact yet.[/dim]")
    elif cmd == "clear":
        messages[:] = [m for m in messages if m["role"] == "system"]
        if pending_images is not None:
            pending_images.clear()
        console.print("[dim]Cleared.[/dim]")
    elif cmd == "image":
        if pending_images is None:
            console.print("[dim]/image not available in this mode[/dim]")
        elif not arg:
            console.print("[dim]Usage: /image <file path>[/dim]")
        else:
            p = Path(arg)
            if not p.exists():
                console.print(f"[red]File not found:[/red] {escape(arg)}", soft_wrap=True)
            else:
                pending_images.append(str(p.resolve()))
                console.print(
                    f"[dim]Queued {escape(p.name)} - will attach to your next "
                    f"message[/dim]",
                    soft_wrap=True,
                )
    elif cmd == "images":
        if pending_images:
            for f in pending_images:
                console.print(f"[dim]  {escape(f)}[/dim]", soft_wrap=True)
        else:
            console.print("[dim]No images queued.[/dim]")
    elif cmd == "system":
        if arg:
            for i in range(len(messages) - 1, -1, -1):
                if messages[i]["role"] == "system":
                    messages.pop(i)
            messages.insert(0, {"role": "system", "content": arg})
            console.print("[dim]System prompt updated.[/dim]")
        else:
            console.print("[dim]Usage: /system <text>[/dim]")
    elif cmd == "save":
        _cmd_save(arg, messages, console)
    elif cmd == "save-media":
        _cmd_save_media(arg, console)
    elif cmd == "temp":
        try:
            requested = float(arg)
        except ValueError:
            console.print("[dim]Usage: /temp 0.7[/dim]")
        else:
            # Clamp to a sane sampling range; negative or huge temps are not
            # meaningful and would otherwise be stored verbatim.
            clamped = max(0.0, min(2.0, requested))
            gen_opts["temperature"] = clamped
            if clamped != requested:
                console.print(
                    f"[dim]temperature clamped to {clamped} (valid range 0..2)[/dim]"
                )
            else:
                console.print(f"[dim]temperature = {clamped}[/dim]")
    elif cmd in ("sampler", "samplers"):
        from .samplers import change, listing
        if arg:
            try:
                gen_opts["samplers"] = change(gen_opts.get("samplers") or {}, arg)
            except ValueError as e:
                console.print(f"[yellow]{escape(str(e))}[/yellow]")
                return False
            if sampler_report is not None:
                sampler_report.clear()
        for line in listing(gen_opts.get("samplers") or {}, sampler_report):
            console.print(f"[dim]{escape(line)}[/dim]", soft_wrap=True)
    elif cmd == "thinking":
        from .thinking import CHOICES, listing as thinking_listing
        if arg and arg.lower() not in CHOICES:
            console.print("[dim]Usage: /thinking on, off or auto[/dim]")
        else:
            if arg:
                gen_opts["thinking"] = arg.lower()
            console.print(f"[dim]{thinking_listing(gen_opts.get('thinking'))}[/dim]")
    elif cmd == "tokens":
        try:
            requested = int(arg)
        except ValueError:
            console.print("[dim]Usage: /tokens 2048[/dim]")
        else:
            # max_tokens must be at least 1; cap absurd values so a typo cannot
            # request an effectively unbounded generation.
            MAX_TOKENS_CAP = 1_000_000
            clamped = max(1, min(MAX_TOKENS_CAP, requested))
            gen_opts["max_tokens"] = clamped
            if clamped != requested:
                console.print(
                    f"[dim]max_tokens clamped to {clamped} "
                    f"(valid range 1..{MAX_TOKENS_CAP})[/dim]"
                )
            else:
                console.print(f"[dim]max_tokens = {clamped}[/dim]")
    elif cmd == "help":
        console.print(
            "[dim]"
            "/exit                   quit\n"
            "/clear                  clear chat history\n"
            "/image <path>           queue a local image for the next message\n"
            "/images                 list queued images\n"
            "/system <text>          set system prompt\n"
            "/save \\[file]            save conversation to JSON\n"
            "/compact                summarise older turns to free context\n"
            "/generate-image <prompt> generate an image (built in, or ComfyUI)\n"
            "/generate-music <tags>  generate music (built in, or ComfyUI)\n"
            "/generate-video <prompt> generate a clip (built in, or ComfyUI)\n"
            "/save-media \\[file]      keep the last generated file (privacy mode)\n"
            "/temp <float>           sampling temperature\n"
            "/sampler \\[name]        show or switch optional samplers (DRY, XTC, min-p)\n"
            "/thinking \\[on|off|auto] show or set thinking for this chat\n"
            "/tokens <int>           max response tokens"
            "[/dim]"
        )
    else:
        console.print(f"[dim]Unknown: /{escape(cmd)} -- try /help[/dim]")
    return False




def _save_chat(messages: list, filepath: str) -> None:
    from rich.markup import escape

    from localm.storekit import save_text

    try:
        save_text(Path(filepath), json.dumps(messages, indent=2, ensure_ascii=False))
        console.print(f"[green]✓[/green] Saved: {escape(filepath)}", soft_wrap=True)
    except OSError as e:
        reason = e.strerror or type(e).__name__
        console.print(f"[red]Save failed: {escape(reason)}: {escape(filepath)}[/red]",
                      soft_wrap=True)
    except Exception as e:
        console.print(f"[red]Save failed: {escape(str(e))}[/red]", soft_wrap=True)
