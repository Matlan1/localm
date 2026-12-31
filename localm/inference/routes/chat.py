# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inference routes: chat completions, embeddings, and raw completions.

These are the heaviest routes - they read the live engine and inference semaphore
from the http_server module globals, the session-scoped audit/transcript from
ctx, and call the streaming/completion helpers that stay on http_server
(_stream_sse, _stream_sse_completion, _complete, _audit_exchange,
_protocol_messages_to_dicts).

NOTE on the local ``ctx``: each handler builds its own per-request
``ChatHookContext`` named ``ctx`` (the chat-pipeline turn context), so the
session-scoped SessionRecorder is unpacked from the register ``ctx`` into the
module-style local ``_recorder`` once at the top of register(), before any
handler body shadows ``ctx``. Each request passes it, capped for that caller
(``_caller_recorder``), as ``audit`` with ``transcript=None``: _audit_exchange
resolves the log and transcript of the session mode in force when the exchange
is recorded.
"""

from __future__ import annotations

import asyncio
import functools
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response

import localm.inference.http_server as _hs
from localm.audit import FOLLOW_MODEL_HEADER
from localm import scopes
from localm.inference.backends.base import (
    RAW_PROMPT_UNSUPPORTED_MESSAGE, EmbedBatchTooLargeError,
    GrammarUnsupportedError,
    InvalidGrammarError, PretokenizerUnsafeInputError, RerankerHeadMissingError,
    RerankInputError,
    TriggerValidatorUnavailableError, messages_contain_audio, messages_contain_image,
)
from localm.inference.chat_pipeline import ChatHookContext
from localm.inference.code_sampling import coding_default_source, request_repeat_penalty
from localm.inference.load_lease import LoadBusyError
from localm.inference import samplers
from localm.inference.gbnf import check_grammar_structure, validate_trigger_patterns
from localm.inference.inference_gate import InferenceGate, exclusively
from localm.inference.openai_compat import (
    UnsupportedFieldError, check_chat_request, check_completion_request, include_usage,
    logprobs_of, max_tokens_of, reply_limit_chosen, thinking_of,
)
from localm.inference.pretokenizer_guard import count_tokens_or_estimate
from localm.inference.response_format import (
    ResponseFormatError, after_think, combine, format_grammar, parse_response_format,
)
from localm.inference.stop_sequences import apply_stop
from localm.inference.tool_calling import (
    ToolChoice, ToolsError, has_tool_history, parse_tool_choice, validate_tools,
)
from localm.inference.tool_request import engine_tool_request
from localm.inference.protocol import (
    CHECKING_GRAMMAR_STATUS, LOADING_MODEL_STATUS, PROCESSING_PROMPT_STATUS,
    RUNNING_CHAT_HOOKS_STATUS, ChatRequest, CompletionRequest, EmbeddingRequest,
    RerankRequest, SamplerOptions, grammar_field, make_chunk_id, repeating_field,
)
from localm.inference.saved_samplers import (THINKING_HEADER, SamplerUnsupportedError, choose,
                                              saved_thinking, thinking_word)
from localm.streaming_response import StreamingResponse


def _entry_path_is_folder(entry: dict) -> bool:
    """True when registry *entry*'s ``path`` names an existing folder; False
    for an empty, missing, malformed or ``..`` path without touching the
    filesystem. Blocking:
    call it off the event loop."""
    from localm.model_manager.registry import _entry_path
    raw = _entry_path(entry)
    return bool(raw) and Path(raw).is_dir()


INPUT_REFUSED = "input"
INPUT_REFUSED_LATEST = "input-latest"


def _trailing_user_messages(messages: list) -> list:
    """The user messages at the end of *messages* (the newest turn, with the
    attachments sent as their own user messages), oldest first."""
    out = []
    for m in reversed(messages):
        if not isinstance(m, dict) or m.get("role") != "user":
            break
        out.append(m)
    return out[::-1]


async def _input_refusal_headers(engine, client_messages: list) -> dict:
    """The ``X-Localm-Refusal`` header for a pre-tokenizer refusal of a chat
    request: ``input-latest`` when the request's newest user turn
    (:func:`_trailing_user_messages` of *client_messages*, the messages as the
    client sent them) is refused on its own, else ``input`` (the refused text
    is earlier in the conversation, or was added to it on the server). A
    failure of the check itself is logged and answers ``input``."""
    latest = _trailing_user_messages(client_messages)
    if latest:
        try:
            await asyncio.get_running_loop().run_in_executor(
                None, engine.count_messages_tokens, latest)
        except PretokenizerUnsafeInputError:
            return {_hs.MEDIA_REFUSAL_HEADER: INPUT_REFUSED_LATEST}
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("could not tell which message the pre-tokenizer refused: %s", e)
    return {_hs.MEDIA_REFUSAL_HEADER: INPUT_REFUSED}


def register(app: FastAPI, ctx) -> None:
    # Session-scoped objects, unpacked before the handler bodies (each of which
    # rebinds a local ``ctx`` for its own chat-pipeline turn).
    _recorder = ctx.recorder

    def _caller_recorder(request: Request):
        """The server's recorder capped for this request's caller (see
        http_server.caller_recorder)."""
        return _hs.caller_recorder(_recorder, request)
    _require_auth = _hs._require_auth
    _require_chat = _hs.require_scope(scopes.CHAT)
    _touch_activity = _hs._touch_activity
    _protocol_messages_to_dicts = _hs._protocol_messages_to_dicts
    _stream_sse = _hs._stream_sse
    _stream_sse_completion = _hs._stream_sse_completion
    _complete = _hs._complete
    _generate_full = _hs._generate_full
    _audit_exchange = _hs._audit_exchange
    _pin_engine = _hs._pin_engine
    _memory_used_header = _hs._memory_used_header
    _capability_route_header = _hs._capability_route_header

    def _compacted_header(compacted: bool) -> dict:
        """``{"X-Localm-Context-Compacted": "1"}`` when this request's history
        was compacted to fit the answering model's context window, else ``{}``.
        The client's own copy of the history is unchanged."""
        return {"X-Localm-Context-Compacted": "1"} if compacted else {}

    def _no_status(_text: str) -> None:
        return None

    _shadow_warned: set = set()

    def _warn_folder_shadows_pinned_embedder(name: str) -> None:
        """Log once per name that a registered model folder shares its name with
        the pinned embedding model, which answers /v1/embeddings for that name."""
        if name in _shadow_warned:
            return
        _shadow_warned.add(name)
        from localm.debuglog import logger as _log
        _log.warning(
            "a registered model folder is named '%s', the same as the pinned "
            "embedding model; /v1/embeddings for that name is answered by the "
            "pinned model, not the folder. Rename the folder (localm rename) to "
            "use it for embeddings.", name)

    _SAMPLING_FIELDS = ("min_p", "presence_penalty", "frequency_penalty")

    def _sampling_kwargs(req) -> dict:
        """The sampling options *req* sets, by name. A penalty of 0 applies nothing
        and is left out."""
        out = {k: getattr(req, k) for k in _SAMPLING_FIELDS if getattr(req, k) is not None}
        for key in ("presence_penalty", "frequency_penalty"):
            if out.get(key) == 0:
                del out[key]
        return out

    def _check_sampling(engine, sampling: dict) -> None:
        """400 naming the options in *sampling* the engine cannot apply."""
        if not sampling:
            return
        refused = engine.unsupported_sampling(sampling)
        if refused:
            pronoun = "it" if len(refused) == 1 else "them"
            raise HTTPException(
                400, f"{', '.join(refused)} cannot be applied by model "
                     f"{engine.display_name!r}; omit {pronoun}")

    def _name_unused_samplers(reply: Response, req) -> Response:
        """*reply*, which another localm sent for *req*, saying that it used none of
        the optional samplers when it is a complete answer that says nothing."""
        kind = reply.headers.get("content-type", "")
        if (reply.status_code == 200 and samplers.HEADER not in reply.headers
                and not kind.startswith("text/event-stream")):
            reply.headers.update(samplers.unreported_by_peer(
                {name: getattr(req, name) for name in samplers.NAMES}).header())
        return reply

    async def _resolve_samplers(engine, req, sampling: dict, *, tools: bool = False,
                                strict: bool = False) -> samplers.Resolution:
        """What the samplers of *req* come to on *engine* (``saved_samplers.choose``),
        with the ``min_p`` to use put into *sampling*. *tools*: the request carries
        callable tools; *strict*: the reply is bound to a format. 400 for two that
        cannot run together and for one the engine cannot run. The settings are read
        off the event loop, so a slow read is waited for; hold the engine's pin."""
        options = getattr(req, "sampler_options", None) or SamplerOptions()
        requested = {name: getattr(req, name) for name in samplers.NAMES
                     if getattr(req, name) is not None}
        if not requested and "min_p" not in sampling and not options.use_saved:
            return samplers.Resolution()
        temperature = req.temperature
        cfg = None
        if temperature is None or options.use_saved:
            from localm.config import load_config
            cfg = await asyncio.get_running_loop().run_in_executor(None, load_config)
            if temperature is None:
                temperature = cfg["temperature"]
        try:
            found = choose(
                engine, requested, temperature=temperature,
                truncation={name: getattr(req, name) for name in ("top_k", "top_p", "min_p")},
                use_saved=options.use_saved, skip_unsupported=options.skip_unsupported,
                coding=tools, strict=strict, cfg=cfg)
        except (samplers.SamplerConflictError, SamplerUnsupportedError) as e:
            raise HTTPException(400, str(e)) from e
        sampling.pop("min_p", None)
        if found.min_p is not None:
            sampling["min_p"] = found.min_p
        return found

    def _check_logprobs(engine, stream_pipeline) -> None:
        """400 when *engine* cannot report token log probabilities, or when
        *stream_pipeline* (a streamed request's chat pipeline) has a stream hook
        that may rewrite the pieces they describe."""
        if not engine.supports_logprobs:
            raise HTTPException(
                400, f"logprobs cannot be returned by model {engine.display_name!r}; "
                     "omit logprobs and top_logprobs")
        if stream_pipeline is not None and stream_pipeline.has("stream"):
            raise HTTPException(
                400, "logprobs cannot be returned on a streamed reply while a plugin "
                     "rewrites the stream; send stream: false or omit logprobs")

    async def _prepare_chat(req: ChatRequest, request: Request, messages: list,
                            route, say, tools=(),
                            choice: Optional[ToolChoice] = None,
                            fmt: Optional[str] = None) -> SimpleNamespace:
        """Resolve (loading if needed) the engine that answers *req*, run the
        inlet hooks and every pre-generation check. Returns the prepared request,
        which holds an engine pin the caller must release; raises HTTPException
        for a refused request, holding no pin. ``say(text)`` is called with the
        status of each phase as it starts, on the event loop thread. *tools* and
        *choice* are the request's validated tools and tool_choice, *fmt* the
        grammar its response_format compiles to."""
        choice = choice or ToolChoice("none")
        client_messages = messages
        only_loaded = req.load_model is False
        say(LOADING_MODEL_STATUS)
        engine = None
        if route.routed:
            load_errors = []
            skipped_now = []
            refused = None
            for _cand in route.candidates or (route.resolved,):
                routed_status = _hs.loading_routed_status(_cand, route.current,
                                                          sorted(route.gaps))

                def _say_routed(text, _status=routed_status):
                    say(_status if text == LOADING_MODEL_STATUS else text)
                try:
                    # activate=False: answering one request with the routed
                    # model does not make it the model every later unnamed
                    # request resolves to. skip_if_latched: a load that failed
                    # while this request waited for the model is not repeated.
                    # routed: only models routing loaded may be unloaded for
                    # it, and a load that would need the user's yes is refused;
                    # a route the request accepted in advance loads like a
                    # model the user picked, under the unload_for_room setting,
                    # except that no model answering a request is unloaded.
                    loaded_before = _hs._is_reusable(_hs._engines.get(_cand))
                    engine = await _hs.get_engine(_cand, activate=False,
                                                  skip_if_latched=True,
                                                  routed=not route.accepted,
                                                  on_status=_say_routed,
                                                  spare_busy=route.accepted,
                                                  only_loaded=only_loaded)
                    if route.accepted and not loaded_before:
                        _hs.mark_routing_loaded(_cand)
                except _hs.LoadSkipped as e:
                    skipped_now.append(e.skipped)
                    continue
                except _hs.RouteRefused as e:
                    refused = refused or e
                    continue
                except (HTTPException, OSError, ValueError) as e:
                    detail = getattr(e, "detail", None) or f"{type(e).__name__}: {e}"
                    load_errors.append(f"{_cand}: {detail}")
                    from localm.debuglog import logger as _dbg
                    _dbg.warning("capability routing: could not load %s for a "
                                 "request %s lacks (%s): %s", _cand, route.current,
                                 ", ".join(sorted(route.gaps)), detail)
                    continue
                if _cand != route.resolved:
                    route = route.answered_by(_cand)
                break
            if skipped_now:
                route = route.with_skipped(skipped_now)
            if engine is None and refused is not None:
                route = route.asked(refused.model, refused.fit, load_errors)
            elif engine is None:
                route = route.without_route(load_errors)
        if route.has_gap:
            from localm.debuglog import logger as _dbg
            _dbg.info("capability routing: %s", route.describe())
        routed_placement = (getattr(engine, "gpu_placement", None)
                            if route.routed and engine is not None else None)
        if isinstance(routed_placement, dict) and routed_placement.get("degraded"):
            from localm.debuglog import logger as _dbg
            from localm.inference.engine import describe_gpu_placement
            from localm.inference.engine import placement_moves_layers
            if placement_moves_layers(routed_placement):
                _dbg.warning("capability routing: %s answers with %s (slower)",
                             route.resolved, describe_gpu_placement(routed_placement))
            else:
                _dbg.info("capability routing: %s answers with %s",
                          route.resolved, describe_gpu_placement(routed_placement))

        if engine is None:
            engine = await _hs.get_engine(
                req.model, on_status=say, caller=request, only_loaded=only_loaded,
                keep_active=bool(request.headers.get(FOLLOW_MODEL_HEADER)))
        # Report the model that actually answered when the request named none
        # or was routed. Both an omitted field (None) and an explicit "" are
        # falsy and fall through to engine.display_name; an explicit "localm"
        # that was not routed echoes back unchanged.
        reported_model = (engine.display_name if route.routed
                          else (req.model or engine.display_name))
        # Pin the engine synchronously, before the inlet or any other await, so a
        # concurrent model load cannot evict it mid-request. Released below when
        # preparation fails, otherwise by whoever answers the prepared request.
        _hs._pin(engine)
        try:
            _touch_activity(engine.display_name)
            asked_thinking = thinking_of(req)
            if (asked_thinking is None and req.reasoning_effort is None
                    and req.sampler_options and req.sampler_options.use_saved
                    and req.sampler_options.saved_thinking):
                asked_thinking = await asyncio.get_running_loop().run_in_executor(
                    None, saved_thinking)

            # Chat-pipeline hooks. The inlet runs here, so token counting and
            # inference see the transformed messages. The per-request context is
            # built whenever a pipeline is present, so the inlet, stream and outlet
            # of this turn share one ctx.
            pipeline = getattr(request.app.state, "chat_pipeline", None)
            ctx = None
            if pipeline is not None:
                from localm.inference.http_server import caller_scopes, principal_id
                ctx = ChatHookContext(
                    # reported_model, not req.model: a hook that reads model_id to
                    # decide behaviour must see the model actually in use. An
                    # explicit "localm" passes through unchanged.
                    model_id=reported_model, stream=req.stream,
                    request_id=make_chunk_id(),
                    principal=principal_id(request),
                    scopes=tuple(caller_scopes(request) or ()),
                )
                ctx.state["client_id"] = request.headers.get("x-client-id", "")
                ctx.state["other_page"] = _hs.other_page(request)
                ctx.state["capacity"] = engine.context_capacity()
                live = getattr(engine, "live_context", None)
                ctx.state["window"] = (live.get("n_ctx") if isinstance(live, dict)
                                       else ctx.state["capacity"])
                ctx.state["thinking"] = asked_thinking
                ctx.state["engine"] = engine
                ctx.on_status = say
                ctx.gone = getattr(request.state, "client_gone", None) or ctx.gone
                if pipeline.has("inlet"):
                    say(RUNNING_CHAT_HOOKS_STATUS)
                    messages = await pipeline.run_inlet(messages, ctx)

            offered = None
            if tools or has_tool_history(messages):
                offered = await asyncio.get_running_loop().run_in_executor(
                    None, engine_tool_request, engine, list(tools), choice,
                    req.parallel_tool_calls is not False)
                messages = offered.render(messages)

            if (_hs._engine_is_encoder_decoder(engine)
                    and request.headers.get("x-client-id", "") == "chat"):
                messages = [m for m in messages
                            if not (isinstance(m, dict) and m.get("role") == "system")]
                if ctx is not None and ctx.state.get("memory_used"):
                    ctx.state["memory_used"] = []

            sem = _hs._inference_sems.setdefault(engine.display_name, InferenceGate())

            # Reject image input on a text-only model with a 400 instead of dropping
            # the picture. GGUF is always text-only; an unloaded HF model's
            # multimodal support is known only after loading, so load first.
            if messages_contain_image(messages) and not engine.supports_images:
                if not engine.loaded and engine.can_be_multimodal:
                    say(LOADING_MODEL_STATUS)
                    loop = asyncio.get_running_loop()
                    async with exclusively(sem):
                        await loop.run_in_executor(None, engine.load)
                if not engine.supports_images:
                    # supports_images is False here, so an mmproj_path set on the
                    # backend means the projector failed to load; the guidance names
                    # that cause rather than "text-only".
                    from localm.model_manager import vision_input_guidance
                    backend = getattr(engine, "_backend", None)
                    has_projector = bool(getattr(backend, "mmproj_path", None))
                    hears = getattr(engine, "supports_audio", False) is True
                    audio_only = hears and has_projector
                    mmproj_failed = has_projector and not hears
                    active_model_path = getattr(backend, "model_path", None)
                    detail = vision_input_guidance(
                        mmproj_failed=mmproj_failed,
                        active_model_path=active_model_path,
                        audio_only=audio_only, suggested=route.suggested)
                    if route.load_errors:
                        detail += (" An installed model that can read images "
                                   "could not be loaded: "
                                   + "; ".join(route.load_errors))
                    if route.skipped:
                        detail += f" {route.describe_skipped()}."
                    raise HTTPException(400, detail, headers={_hs.MEDIA_REFUSAL_HEADER: "image",
                                                              **_capability_route_header(route)})

            # Reject audio input on a model without an audio encoder the same way.
            if messages_contain_audio(messages) and getattr(engine, "supports_audio", False) is not True:
                if not engine.loaded and engine.can_be_multimodal:
                    say(LOADING_MODEL_STATUS)
                    loop = asyncio.get_running_loop()
                    async with exclusively(sem):
                        await loop.run_in_executor(None, engine.load)
                if getattr(engine, "supports_audio", False) is not True:
                    from localm.model_manager import audio_input_guidance
                    backend = getattr(engine, "_backend", None)
                    projector_failed = (bool(getattr(backend, "mmproj_path", None))
                                        and engine.supports_images is not True)
                    detail = audio_input_guidance(projector_failed=projector_failed,
                                                  suggested=route.suggested)
                    if route.load_errors:
                        detail += (" An installed model that can take audio "
                                   "could not be loaded: "
                                   + "; ".join(route.load_errors))
                    raise HTTPException(400, detail, headers={_hs.MEDIA_REFUSAL_HEADER: "audio",
                                                              **_capability_route_header(route)})

            sampling = _sampling_kwargs(req)
            skipping = bool(req.sampler_options and req.sampler_options.skip_unsupported)
            _check_sampling(engine, {k: v for k, v in sampling.items()
                                     if not (skipping and k == "min_p")})
            resolved_samplers = await _resolve_samplers(
                engine, req, sampling, tools=bool(tools) and choice.kind != "none",
                strict=fmt is not None or bool(req.grammar and not req.grammar_lazy))
            logprobs = logprobs_of(req)
            if logprobs is not None:
                _check_logprobs(engine, pipeline if req.stream else None)

            grammar, grammar_lazy, grammar_triggers = (
                req.grammar, req.grammar_lazy, req.grammar_triggers)
            grammar_dropped = False
            from_tools = bool(tools) and choice.kind != "none"
            if not from_tools:
                offered = None
            if offered is not None:
                try:
                    grammar, grammar_lazy, grammar_triggers = offered.grammar()
                except ToolsError as e:
                    raise HTTPException(400, str(e)) from e
            thinking = asked_thinking
            if thinking_of(req) is None and thinking and fmt is not None:
                thinking = None   # a saved "on" gives way to a fixed answer format
            from_format = fmt is not None and (not from_tools or choice.kind == "auto")
            if from_format and fmt is not None:
                format_text = fmt
                if from_tools and grammar:
                    format_text = combine(grammar, format_text)
                    grammar_lazy, grammar_triggers = False, None
                if thinking is None:
                    thinking = False
                elif thinking:
                    format_text = after_think(format_text)
                grammar = format_text
            max_tokens = max_tokens_of(req)
            if (max_tokens is None and from_tools
                    and _hs._engine_reply_reserve(engine) is None):
                chosen = await asyncio.get_running_loop().run_in_executor(
                    None, reply_limit_chosen)
                max_tokens = None if chosen else 0
            repeat_penalty = request_repeat_penalty(
                req.repeat_penalty, engine, tools=from_tools)
            repeat_penalty_source = coding_default_source(req.repeat_penalty, repeat_penalty)
            gen_kwargs: dict[str, Any] = dict(
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                repeat_penalty=repeat_penalty,
                repeat_penalty_source=repeat_penalty_source,
                grammar=grammar,
                seed=req.seed,
                stop=req.stop,
                thinking=thinking,
                cache_prompt=False if req.cache_prompt is False else None,
                samplers=resolved_samplers.values or None,
                tool_names=offered,
                max_tool_calls=1 if offered and req.parallel_tool_calls is False else None,
                logprobs=logprobs,
                **sampling,
            )
            # Strip None so Engine uses its config defaults
            gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
            ignored = sorted(k for k in (req.chat_template_kwargs or {})
                             if k != "enable_thinking")
            if ignored:
                from localm.debuglog import logger as _dbg
                _dbg.debug("chat_template_kwargs keys ignored: %s", ignored)
            if from_tools and grammar_lazy:
                gen_kwargs["grammar_lazy"] = True
                gen_kwargs["grammar_triggers"] = grammar_triggers
            elif req.grammar_lazy:
                # A lazy grammar without its trigger patterns can never engage.
                if not req.grammar or not req.grammar_triggers:
                    raise HTTPException(
                        400, "grammar_lazy requires both grammar and grammar_triggers")
                # A caller-supplied trigger pattern reaches native std::regex matching
                # against an uncapped, growing buffer on every token, so it is rejected
                # up front. run_in_executor, not a direct call: the probe can block
                # until its timeout and must not hold the event loop.
                say(CHECKING_GRAMMAR_STATUS)
                try:
                    await asyncio.get_running_loop().run_in_executor(
                        None, validate_trigger_patterns, req.grammar_triggers)
                except TriggerValidatorUnavailableError as e:
                    # Handled before the InvalidGrammarError arm: the pattern was
                    # never checked. Status comes from the shared table.
                    raise HTTPException(_hs.backend_error_status(e), str(e)) from e
                except InvalidGrammarError as e:
                    raise HTTPException(400, f"Invalid grammar trigger: {e}") from e
                gen_kwargs["grammar_lazy"] = True
                gen_kwargs["grammar_triggers"] = req.grammar_triggers

            # Reject a malformed grammar with a 400 up front, before streaming starts,
            # so both the stream and non-stream paths get a real 4xx.
            if grammar:
                say(CHECKING_GRAMMAR_STATUS)
                try:
                    # Pure-Python structural check first and unconditionally, with no
                    # RPC, so it also covers the RunnerBusy-deferred path below.
                    # Rejects a deeply unbalanced grammar before the native GBNF
                    # parser sees it.
                    check_grammar_structure(grammar)
                    # Off the event loop, for the same reason the trigger probe
                    # above is: validate_grammar's backend RPC waits on the
                    # isolated model worker, so a direct call here would freeze
                    # the single event loop for every concurrent request, not
                    # just this one, for as long as that worker takes to answer.
                    # The executor re-raises in this coroutine, so every arm
                    # below still catches exactly what it caught before.
                    await asyncio.get_running_loop().run_in_executor(
                        None, lambda e=engine: e.validate_grammar(
                            grammar, lazy=bool(grammar_lazy)))
                except GrammarUnsupportedError as e:
                    # The backend cannot apply a grammar at all. Separate from the
                    # InvalidGrammarError arm below, and above the `if req.stream:`
                    # branch so the streaming and non-streaming paths get the same
                    # status and reason.
                    if from_format:
                        raise HTTPException(
                            400, f"response_format needs grammar-constrained sampling, "
                                 f"which this model cannot do: {e}") from e
                    if from_tools and choice.kind == "auto":
                        for key in ("grammar", "grammar_lazy", "grammar_triggers"):
                            gen_kwargs.pop(key, None)
                        grammar_dropped = True
                        from localm.debuglog import logger as _dbg
                        _dbg.info("tools: %s cannot apply a grammar; tool calls are "
                                  "read from the reply without one", engine.display_name)
                    elif from_tools:
                        raise HTTPException(
                            400, f"tool_choice {choice.kind!r} needs grammar-constrained "
                                 f"sampling, which this model cannot do: {e}") from e
                    else:
                        raise HTTPException(400, str(e)) from e
                except InvalidGrammarError as e:
                    what = ("response_format grammar" if from_format
                            else "tool grammar" if from_tools else "grammar")
                    raise HTTPException(400, f"Invalid {what}: {e}") from e
                except RuntimeError as e:
                    # A bare RuntimeError means the isolated worker crashed, timed
                    # out, or returned something unexpected while checking the
                    # grammar. Reported as a worker fault; the message does not claim
                    # the model will reload.
                    raise HTTPException(
                        503, f"Grammar validation failed: the model worker "
                        f"faulted ({e}).") from e

            # Pre-dispatch context capacity guard: count prompt tokens on the
            # inlet-transformed messages, compact when approaching the ceiling, and
            # reject an oversized request with HTTP 413.
            loop = asyncio.get_running_loop()
            say(PROCESSING_PROMPT_STATUS)
            try:
                prompt_tokens = await loop.run_in_executor(
                    None, engine.count_messages_tokens, messages)
            except PretokenizerUnsafeInputError as e:
                # Counting tokenizes, so this is where the refusal surfaces on an
                # ordinary chat: before the generation call whose own handler
                # would otherwise be the one to report it.
                raise HTTPException(400, str(e), headers=await _input_refusal_headers(
                    engine, client_messages)) from e

            async def less_memory(engine, capacity, tokens):
                """The prompt's tokens after its remembered facts gave way to the small
                block, when the prompt leaves too little of *capacity* for the reply."""
                state = ctx.state if ctx is not None else {}
                if ("less_memory" not in state or not _hs._reply_room_short(
                        capacity, tokens, _hs._engine_is_encoder_decoder(engine),
                        _hs._engine_reply_reserve(engine))
                        or not state.pop("less_memory")(messages)):
                    return tokens
                try:
                    return await loop.run_in_executor(None, engine.count_messages_tokens, messages)
                except PretokenizerUnsafeInputError as e:
                    raise HTTPException(400, str(e), headers=await _input_refusal_headers(
                        engine, client_messages)) from e

            from localm.inference.compact import compactable
            prompt_tokens = await less_memory(engine, engine.context_capacity(), prompt_tokens)
            declared = max(req.min_context or 0, req.context_reserve or 0)
            engine, capacity = await _hs.fit_context_window(
                engine, prompt_tokens, declared, messages, on_status=say)
            prompt_tokens = await less_memory(engine, capacity, prompt_tokens)
            compacted_here = False
            compact_in_stream = False
            if (_hs._needs_compaction(capacity, prompt_tokens, messages,
                                      encoder_decoder=_hs._engine_is_encoder_decoder(engine),
                                      reply_reserve=_hs._engine_reply_reserve(engine))
                    and compactable(messages)):
                if req.stream:
                    # The stream compacts after its role chunk, behind a
                    # "Compacting conversation..." status, and refuses an
                    # overflow in the stream.
                    compact_in_stream = True
                    compacted_here = True
                else:
                    new_messages, changed, gone = await _hs._compact_for_capacity(
                        engine, messages, request)
                    if gone:
                        raise HTTPException(499, _hs.COMPACTION_DISCONNECT_DETAIL)
                    if changed:
                        messages = list(new_messages)
                        compacted_here = True
                        try:
                            prompt_tokens = await loop.run_in_executor(
                                None, engine.count_messages_tokens, messages)
                        except PretokenizerUnsafeInputError as e:
                            # The compaction SUMMARY is model-generated text, so
                            # it can carry a run of its own. This count gates the
                            # generation, so it refuses rather than estimating.
                            raise HTTPException(400, str(e), headers={
                                _hs.MEDIA_REFUSAL_HEADER: INPUT_REFUSED}) from e
                        engine, capacity = await _hs.fit_context_window(
                            engine, prompt_tokens, None, [], on_status=say)

            if (not compact_in_stream and isinstance(capacity, int) and capacity > 0
                    and isinstance(prompt_tokens, int) and prompt_tokens > capacity):
                reason = await loop.run_in_executor(
                    None, _hs.context_limit_reason, engine, capacity)
                raise HTTPException(
                    413, _hs.context_overflow_detail(
                        prompt_tokens, capacity,
                        encoder_decoder=_hs._engine_is_encoder_decoder(engine),
                        reply_reserve=_hs._engine_reply_reserve(engine),
                        limit=reason),
                    headers=_capability_route_header(route))

        except BaseException:
            _hs._unpin(engine)
            raise
        return SimpleNamespace(
            engine=engine, messages=messages, reported_model=reported_model,
            sem=sem, pipeline=pipeline, ctx=ctx, gen_kwargs=gen_kwargs,
            prompt_tokens=prompt_tokens, compact_in_stream=compact_in_stream,
            compacted_here=compacted_here, route=route, grammar_dropped=grammar_dropped,
            routed_placement=routed_placement, include_usage=include_usage(req),
            setting_headers={
                **resolved_samplers.header(),
                **({THINKING_HEADER: thinking_word(asked_thinking)}
                   if req.sampler_options and req.sampler_options.use_saved else {})},
            recorder=_caller_recorder(request), show_path=_hs.path_formatter(request))

    def _prepared_engine(prepared) -> object:
        return prepared.engine

    def _record_stopped(prepared) -> None:
        """Record the exchange of *prepared*, whose client left before its reply began."""
        _audit_exchange(prepared.recorder, None, prepared.messages, "", outcome="stopped")

    def _prepared_headers(prepared) -> dict:
        """The response headers that report how *prepared* was answered."""
        return {
            # "used N memories" plus the recall degrade reason. No-op when
            # memory did not run this turn.
            **_memory_used_header(prepared.ctx),
            # Which model answered and why, when the choice needed explaining.
            **_capability_route_header(prepared.route, prepared.routed_placement),
            **_compacted_header(prepared.compacted_here),
            # Which optional samplers were used, and which were not and why; whether
            # thinking was on for localm's own chat.
            **prepared.setting_headers,
        }

    def _start_stream(prepared, chunk_id):
        """The reply's SSE lines for *prepared*; releases its pin at the end.
        A *chunk_id* continues a stream whose role chunk was already sent."""
        return _pin_engine(prepared.engine, _stream_sse(
            prepared.engine, prepared.messages, prepared.reported_model,
            prepared.sem, audit=prepared.recorder, transcript=None,
            pipeline=prepared.pipeline, ctx=prepared.ctx,
            prompt_tokens=prepared.prompt_tokens,
            compact=prepared.compact_in_stream,
            chunk_id=chunk_id, role_sent=chunk_id is not None,
            include_usage=prepared.include_usage, show_path=prepared.show_path,
            grammar_dropped=prepared.grammar_dropped, **prepared.gen_kwargs))

    async def _respond_complete(prepared, request: Request):
        """The non-streaming reply for *prepared*. Does not release its pin."""
        engine = prepared.engine
        messages = prepared.messages
        reported_model = prepared.reported_model
        sem = prepared.sem
        pipeline = prepared.pipeline
        ctx = prepared.ctx
        prompt_tokens = prepared.prompt_tokens
        route = prepared.route
        compacted_here = prepared.compacted_here
        gen_kwargs = prepared.gen_kwargs
        resp = await _complete(engine, messages, reported_model, sem,
                               audit=prepared.recorder, transcript=None,
                               pipeline=pipeline, ctx=ctx,
                               request=request, prompt_tokens=prompt_tokens,
                               grammar_dropped=prepared.grammar_dropped, **gen_kwargs)
        for _hk, _hv in _memory_used_header(ctx).items():
            resp.headers[_hk] = _hv          # same surface, non-streaming
        for _hk, _hv in _capability_route_header(route, prepared.routed_placement).items():
            resp.headers[_hk] = _hv
        for _hk, _hv in _compacted_header(compacted_here).items():
            resp.headers[_hk] = _hv
        for _hk, _hv in prepared.setting_headers.items():
            resp.headers[_hk] = _hv
        return resp

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_chat)])
    async def chat_completions(req: ChatRequest, request: Request):
        from localm import peer_routing

        try:
            check_chat_request(req)
        except UnsupportedFieldError as e:
            raise HTTPException(400, str(e)) from e

        if not req.messages:
            raise HTTPException(400, "'messages' must not be empty")

        # A request that follows the model in use names none.
        if request.headers.get(FOLLOW_MODEL_HEADER):
            req = req.model_copy(update={"model": None})

        # Plain-dict messages for the backend. Hoisted above engine resolution
        # because capability routing reads them to decide which model answers.
        messages = _protocol_messages_to_dicts(req.messages)

        # Capability routing. Blocking (a registry read plus a probe per
        # candidate), so it runs in an executor. It may replace the model only
        # when the request is not pinned; plan_capability_route decides that
        # and never moves a pinned one.
        _loop = asyncio.get_running_loop()
        route = await _loop.run_in_executor(
            None, functools.partial(
                _hs.plan_capability_route, req.model, messages,
                req.required_capabilities, pin_model=req.pin_model,
                min_context=req.min_context, autoswitch=req.model_autoswitch,
                resident_only=req.load_model is False))
        if req.route_without_asking and req.load_model is not False:
            route = route.accept_suggestion()
            if route.accepted:
                _fit = route.fits.get(route.resolved or "")
                _in_use = _hs.models_in_use(_fit.evicts_user if _fit else ())
                if _in_use:
                    raise _hs.model_in_use_refusal(route.resolved or "", _in_use)

        # An empty model means "no preference" and resolves the same way the None
        # default does. Still a 400 when there is nothing to resolve to.
        if not req.model and route.resolved is None:
            raise HTTPException(400, "Model parameter is required and cannot be empty")

        # A model with an accepted peer route is answered by that peer, raw,
        # bypassing local engine resolution entirely.
        _peer = peer_routing.get_route(route.resolved) if route.resolved else None
        if _peer is not None:
            if route.has_gap:
                from localm.debuglog import logger as _dbg
                _dbg.info("capability routing: %s (answered by peer %s)",
                          route.describe(), _peer.instance_id)
            return _name_unused_samplers(await peer_routing.forward(
                _peer, request, "/v1/chat/completions",
                body=peer_routing.forward_body(_peer, await request.body()),
                headers=_capability_route_header(route)), req)

        try:
            tools = validate_tools(req.tools)
            choice = parse_tool_choice(req.tool_choice, tools)
        except ToolsError as e:
            raise HTTPException(400, str(e)) from e
        if tools and choice.kind != "none" and req.grammar:
            raise HTTPException(400, "tools cannot be combined with a grammar")
        try:
            parsed = parse_response_format(req.response_format)
            fmt, dropped = format_grammar(parsed) if parsed is not None else (None, [])
        except ResponseFormatError as e:
            raise HTTPException(400, str(e)) from e
        if dropped:
            from localm.debuglog import logger as _dbg
            _dbg.info("response_format: not enforced: %s", ", ".join(dropped))
        if fmt is not None and req.grammar:
            raise HTTPException(400, "response_format cannot be combined with a grammar")

        if not req.stream:
            prepared = await _prepare_chat(req, request, messages, route, _no_status,
                                           tools, choice, fmt)
            try:
                return await _respond_complete(prepared, request)
            finally:
                _hs._unpin(prepared.engine)

        # Preparation runs as a task. When it outlasts the grace period, the
        # stream opens at once and reports each phase until the reply starts.
        progress = _hs.PrepProgress()
        request.state.client_gone = progress.gone
        task = asyncio.ensure_future(
            _prepare_chat(req, request, messages, route, progress.set, tools, choice, fmt))
        try:
            done, _pending = await asyncio.wait({task}, timeout=_hs.PREP_STATUS_GRACE_S)
        except BaseException:
            progress.gone.set()
            _hs.release_prepared_on_done(task, _prepared_engine, _record_stopped)
            raise
        sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if not done:
            return StreamingResponse(
                _hs.stream_after_prep(
                    task, progress,
                    (route.resolved if route.routed
                     else req.model or route.resolved or "localm"),
                    _start_stream, engine_of=_prepared_engine,
                    headers_of=_prepared_headers,
                    show_path=_hs.path_formatter(request),
                    on_stop=_record_stopped),
                media_type="text/event-stream", headers=sse_headers)
        prepared = task.result()
        return StreamingResponse(
            _start_stream(prepared, None), media_type="text/event-stream",
            headers={**sse_headers, **_prepared_headers(prepared)})

    @app.post("/v1/embeddings", dependencies=[Depends(_require_auth)])
    async def embeddings(req: EmbeddingRequest, request: Request,
                         response: Response = None):  # pyright: ignore[reportArgumentType]
        # An empty model means "no preference": resolved below to the configured
        # embedder when one exists, otherwise through the general get_engine()
        # resolution. Refused only when there is nothing to fall back to.
        if not req.model and not (_hs._active_model_name or _hs._default_model_name):
            raise HTTPException(400, "Model parameter is required and cannot be empty")

        # Route straight to embed_texts(), with no chat engine lookup, when the
        # requested model is registered as model_type="embedding" or is exactly the
        # configured ``embedding_model``. Both checks are needed: setup-embeddings
        # registers under a prefixed alias while the ``embedding_model`` config value
        # stays the raw known-key string, which is what _make_self_embed sends.
        from localm.config import ConfigReadSlow
        try:
            from localm.config import load_config, load_registry
            _reg = load_registry()
            _emb_cfg_name = str(load_config().get("embedding_model") or "").strip()
        except ConfigReadSlow:
            raise
        except Exception:
            _reg = None
            _emb_cfg_name = ""
        # An omitted model resolves to the configured embedder when one exists.
        # Falls through to the general get_engine() resolution below only when no
        # embedder is configured at all.
        resolved_model = req.model or (_emb_cfg_name or None)

        def shown(name):
            """*name* in the answer: as the caller sent it, else as this caller
            is shown a path (``path_formatter``)."""
            return name if name == req.model else _hs.path_formatter(request)(name)

        _entry = _reg.get((resolved_model or "").strip()) if _reg else None
        _is_registered_embedder = isinstance(_entry, dict) and _entry.get("model_type") == "embedding"
        _is_configured_embedder = bool(_emb_cfg_name) and (resolved_model or "").strip() == _emb_cfg_name
        if (_is_registered_embedder and not _is_configured_embedder
                and isinstance(_entry, dict)):
            from localm.model_manager.registry import entry_is_reranker
            if await asyncio.get_running_loop().run_in_executor(
                    None, entry_is_reranker, (resolved_model or "").strip(), _entry):
                raise HTTPException(
                    422, f"Model {resolved_model!r} is a reranker, not an embedding "
                    "model: it scores query and document pairs (POST /v1/rerank).")
        _is_folder_model = (isinstance(_entry, dict)
                            and await asyncio.get_running_loop().run_in_executor(
                                None, _entry_path_is_folder, _entry))
        if _is_folder_model:
            from localm.inference.embedder import (DEFAULT_EMBEDDING_MODEL,
                                                   KNOWN_EMBEDDING_MODELS)
            _pinned_name = _emb_cfg_name or DEFAULT_EMBEDDING_MODEL
            if (resolved_model or "").strip() == _pinned_name and _pinned_name in KNOWN_EMBEDDING_MODELS:
                _warn_folder_shadows_pinned_embedder(_pinned_name)
                _is_folder_model = False
                _is_configured_embedder = True
        if (_is_registered_embedder or _is_configured_embedder) and not _is_folder_model:
            from localm.inference import reranker as _rr
            from localm.inference.embedder import embed_texts, last_error
            loop = asyncio.get_running_loop()
            texts_emb = [req.input] if isinstance(req.input, str) else req.input
            fmt_emb = (req.encoding_format or "float").lower()
            if fmt_emb not in ("float", "base64"):
                raise HTTPException(
                    400,
                    f"Unsupported encoding_format {req.encoding_format!r}: "
                    "expected 'float' or 'base64'.")
            # A registered embedding GGUF other than the configured embedder is
            # embedded with its own file; None means embed_texts serves it.
            named_path = None
            if not _is_configured_embedder and isinstance(_entry, dict):
                _named = (resolved_model or "").strip()
                _named_entry: dict = _entry
                try:
                    named_path = await loop.run_in_executor(
                        None, lambda: _rr.named_embedding_path(_named, _named_entry))
                except _rr.RerankerModelError as e:
                    raise HTTPException(e.status, str(e)) from e

            def _run_embed():
                if named_path is None:
                    return embed_texts(texts_emb)
                return _rr.embed(named_path, texts_emb)
            # One default-pool worker at a time inside embed_texts; further
            # requests queue here on the loop, holding no worker.
            sem_emb = _hs._get_embedder_sem()
            try:
                async with sem_emb:
                    vecs_emb = await loop.run_in_executor(None, _run_embed)
            except LoadBusyError:
                raise
            except _rr.RerankerUnavailableError as e:
                raise HTTPException(
                    503, f"Embedding model {resolved_model!r} unavailable: "
                         f"{_hs.path_formatter(request)(e)}") from e
            except PretokenizerUnsafeInputError as e:
                # A permanent property of this text against this model, not a
                # transient worker condition, so 400 rather than the 503 below:
                # retrying the same request cannot succeed.
                raise HTTPException(400, str(e)) from e
            except RuntimeError as e:
                # The isolated embedder worker can hard-crash mid-embed on a native
                # GPU-backend fault, which IsolatedEmbedder.embed re-raises. Reported
                # as a 503 carrying the cause.
                raise HTTPException(
                    503, f"Embedding failed: {_hs.path_formatter(request)(e)}") from e
            if vecs_emb is None:
                # Off the event loop: last_error() takes embedder._LOCK, which
                # get_embedder holds across a spawn plus a native load.
                why = await loop.run_in_executor(None, last_error)
                why = _hs.path_formatter(request)(why) if why else "embedding model unavailable"
                raise HTTPException(422, f"Embedding model unavailable ({why}). "
                                    "Run 'localm setup-embeddings'.")

            def _enc_emb(vec):
                if fmt_emb == "base64":
                    import base64
                    import struct
                    buf = struct.pack("<%df" % len(vec), *(float(x) for x in vec))
                    return base64.b64encode(buf).decode("ascii")
                return vec

            _est_tokens = sum(max(1, len(t) // 4) for t in texts_emb if t)
            return {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": i, "embedding": _enc_emb(vec)}
                    for i, vec in enumerate(vecs_emb)
                ],
                # The configured embedder's vectors name the embedding_model it was
                # loaded for (EmbeddedVectors.model). Otherwise resolved_model, which
                # is truthy here: both branches leading into this block require an
                # explicit match against it.
                "model": shown(getattr(vecs_emb, "model", None) or resolved_model),
                "usage": {"prompt_tokens": _est_tokens, "total_tokens": _est_tokens},
            }

        # Resolve without forcing a chat-model load: a GGUF backend (can_embed=False)
        # embeds via the dedicated small embedder, so only a can_embed backend needs
        # a real load. resolved_model equals req.model when the client named one, and
        # is None otherwise.
        engine = await _hs.get_engine(resolved_model, load=False, allow_embedding=True,
                                       caller=request)
        if getattr(getattr(engine, "_backend", None), "can_embed", True):
            engine = await _hs.get_engine(resolved_model, allow_embedding=True, caller=request)
        _touch_activity(engine.display_name)

        # encoding_format: "float" returns plain JSON arrays, "base64" returns each
        # vector as a base64-encoded little-endian float32 buffer. Anything else is
        # rejected up front rather than downgraded to float.
        fmt = (req.encoding_format or "float").lower()
        if fmt not in ("float", "base64"):
            raise HTTPException(
                400,
                f"Unsupported encoding_format {req.encoding_format!r}: "
                "expected 'float' or 'base64'.")

        texts = [req.input] if isinstance(req.input, str) else req.input

        sem = _hs._inference_sems.setdefault(engine.display_name, InferenceGate())
        loop = asyncio.get_running_loop()
        _hs._pin(engine)
        try:
            async with exclusively(sem):
                vecs = await loop.run_in_executor(None, lambda: engine.embed(texts))
        except NotImplementedError as e:
            raise HTTPException(422, str(e)) from e
        except EmbedBatchTooLargeError as e:
            raise HTTPException(413, str(e)) from e
        finally:
            _hs._unpin(engine)

        def _encode(vec):
            if fmt == "base64":
                import base64
                import struct
                buf = struct.pack("<%df" % len(vec), *(float(x) for x in vec))
                return base64.b64encode(buf).decode("ascii")
            return vec

        # Off the event loop: count_tokens is a native tokenizer call per input, and
        # ``input`` is bounded only by the 160 MB body cap.
        # Reports on embeddings that were already computed, so a refusal here
        # estimates rather than failing a request that succeeded. Defensive
        # rather than reachable today: the only backend whose count_tokens can
        # refuse is GgufBackend, whose embed() raises NotImplementedError and is
        # refused above before this line runs.
        total_tokens = await loop.run_in_executor(
            None, lambda: sum(
                count_tokens_or_estimate(engine.count_tokens, t, "an embedding input")
                for t in texts))
        reported_model = resolved_model or engine.display_name
        if getattr(engine, "embeds_via_dedicated", lambda: False)():
            from localm.config import load_config
            from localm.inference.embedder import DEFAULT_EMBEDDING_MODEL
            reported_model = str(load_config().get("embedding_model") or "").strip() \
                or DEFAULT_EMBEDDING_MODEL
            reported_model = shown(reported_model)
            if response is not None:
                response.headers["x-localm-embedding-model"] = reported_model
                response.headers["x-localm-requested-model"] = engine.display_name
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": _encode(vec)}
                for i, vec in enumerate(vecs)
            ],
            # Report the model that actually answered when the request named none:
            # resolved_model is None in that case and falls through to
            # engine.display_name. An explicit "localm" echoes back unchanged.
            "model": shown(reported_model),
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }

    @app.post("/v1/rerank", dependencies=[Depends(_require_auth)])
    async def rerank(req: RerankRequest, request: Request):
        from localm.inference import reranker as _rr
        if not req.query.strip():
            raise HTTPException(400, '"query" must not be empty')
        texts = [d if isinstance(d, str) else d.text for d in req.documents]
        loop = asyncio.get_running_loop()
        try:
            name, path = await loop.run_in_executor(
                None, _rr.resolve_reranker, req.model)
        except _rr.RerankerModelError as e:
            raise HTTPException(e.status, str(e)) from e
        # The reranker shares the embedder's one-worker bound: further requests
        # queue here on the loop, holding no default-pool worker.
        try:
            async with _hs._get_embedder_sem():
                outcome = await loop.run_in_executor(
                    None, lambda: _rr.rerank(path, req.query, texts))
        except (RerankInputError, PretokenizerUnsafeInputError) as e:
            raise HTTPException(400, str(e)) from e
        except RerankerHeadMissingError as e:
            raise HTTPException(422, str(e)) from e
        except _rr.RerankerUnavailableError as e:
            raise HTTPException(
                503, f"Reranker unavailable: {_hs.path_formatter(request)(e)}") from e
        except LoadBusyError:
            raise
        except RuntimeError as e:
            raise HTTPException(503, f"Reranking failed: {e}") from e
        results = _rr.rank_results(outcome.scored, req.top_n, outcome.labels)
        if req.return_documents:
            for row in results:
                row["document"] = {"text": texts[row["index"]]}
        total_tokens = sum(item["tokens"] for item in outcome.scored)
        return {
            "object": "list",
            "model": name,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            "results": results,
        }

    @app.post("/v1/completions", dependencies=[Depends(_require_chat)])
    async def completions(req: CompletionRequest, request: Request,
                          response: Response = None):  # pyright: ignore[reportArgumentType]
        # Same peer-routing short-circuit as /v1/chat/completions above.
        from localm import peer_routing
        try:
            prompt = check_completion_request(req)
        except UnsupportedFieldError as e:
            raise HTTPException(400, str(e)) from e
        _routed_name = (req.model or "").strip()
        if not _routed_name or _routed_name == "localm":
            _routed_name = _hs._resolve_unnamed_model_name() or ""
        _route = peer_routing.get_route(_routed_name) if _routed_name else None
        if _route is not None:
            return _name_unused_samplers(await peer_routing.forward(
                _route, request, "/v1/completions",
                body=peer_routing.forward_body(_route, await request.body())), req)

        # Same resolution as /v1/chat/completions: an empty model is "no preference",
        # refused only when there is nothing to fall back to.
        if not req.model and not (_hs._active_model_name or _hs._default_model_name):
            raise HTTPException(400, "Model parameter is required and cannot be empty")

        engine = await _hs.get_engine(req.model, caller=request,
                                      only_loaded=req.load_model is False)
        # Report the model that actually answered, same as the chat route above.
        reported_model = req.model or engine.display_name
        # Pin synchronously the instant we own the engine; released in the finally
        # below, or by _pin_engine at stream end for a streaming response.
        _hs._pin(engine)
        streaming_handoff = False
        try:
            _touch_activity(engine.display_name)

            # The prompt reaches the model as sent: no chat template and no inlet
            # hooks. *messages* is the exchange as audit and transcript record it.
            if not getattr(engine, "supports_raw_prompt", False):
                raise HTTPException(400, RAW_PROMPT_UNSUPPORTED_MESSAGE)
            messages = [{"role": "user", "content": prompt}]
            sampling = _sampling_kwargs(req)
            _check_sampling(engine, sampling)
            resolved_samplers = await _resolve_samplers(engine, req, sampling)
            if response is not None:
                response.headers.update(resolved_samplers.header())

            pipeline = getattr(request.app.state, "chat_pipeline", None)
            ctx = None
            if pipeline is not None:
                from localm.inference.http_server import caller_scopes, principal_id
                ctx = ChatHookContext(
                    # reported_model, not req.model: a hook that reads model_id to
                    # decide behaviour must see the model actually in use. An
                    # explicit "localm" passes through unchanged.
                    model_id=reported_model, stream=req.stream,
                    request_id=make_chunk_id(),
                    principal=principal_id(request),
                    scopes=tuple(caller_scopes(request) or ()),
                )
                ctx.state["client_id"] = request.headers.get("x-client-id", "")
                ctx.state["other_page"] = _hs.other_page(request)
                ctx.state["capacity"] = engine.context_capacity()
            n_logprobs = logprobs_of(req)
            if n_logprobs is not None:
                _check_logprobs(engine, pipeline if req.stream else None)

            sem = _hs._inference_sems.setdefault(engine.display_name, InferenceGate())

            repeat_penalty = request_repeat_penalty(req.repeat_penalty, engine, tools=False)
            gen_kwargs = dict(
                max_tokens=max_tokens_of(req),
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                repeat_penalty=repeat_penalty,
                repeat_penalty_source=coding_default_source(
                    req.repeat_penalty, repeat_penalty),
                grammar=req.grammar,
                seed=req.seed,
                stop=req.stop,
                logprobs=n_logprobs,
                cache_prompt=False if req.cache_prompt is False else None,
                samplers=resolved_samplers.values or None,
                raw_prompt=prompt,
                **sampling,
            )
            gen_kwargs: dict[str, Any] = {k: v for k, v in gen_kwargs.items()
                                          if v is not None}
            if req.grammar_lazy:
                # Same contract as /v1/chat/completions: lazy needs its triggers.
                if not req.grammar or not req.grammar_triggers:
                    raise HTTPException(
                        400, "grammar_lazy requires both grammar and grammar_triggers")
                # Same up-front trigger-pattern validation as /v1/chat/completions,
                # in an executor so the probe cannot hold the event loop.
                try:
                    await asyncio.get_running_loop().run_in_executor(
                        None, validate_trigger_patterns, req.grammar_triggers)
                except TriggerValidatorUnavailableError as e:
                    # Same arm order and same table-derived status as
                    # /v1/chat/completions: "could not check" is a 503, not a 400.
                    raise HTTPException(_hs.backend_error_status(e), str(e)) from e
                except InvalidGrammarError as e:
                    raise HTTPException(400, f"Invalid grammar trigger: {e}") from e
                gen_kwargs["grammar_lazy"] = True
                gen_kwargs["grammar_triggers"] = req.grammar_triggers

            # Same up-front grammar validation as /v1/chat/completions: a malformed
            # grammar is a 400, never a native fault that latches the silent
            # _grammar_unsupported degrade for every later request.
            if req.grammar:
                try:
                    # Pure-Python structural check first and unconditionally, with no
                    # RPC, so it also covers the RunnerBusy-deferred path below.
                    # Rejects a deeply unbalanced grammar before the native GBNF
                    # parser sees it.
                    check_grammar_structure(req.grammar)
                    # Same off-the-event-loop offload as /v1/chat/completions,
                    # for the same reason - see that route.
                    await asyncio.get_running_loop().run_in_executor(
                        None, lambda: engine.validate_grammar(
                            req.grammar, lazy=bool(req.grammar_lazy)))
                except GrammarUnsupportedError as e:
                    # Same capability refusal as /v1/chat/completions: the backend
                    # cannot apply a grammar at all.
                    raise HTTPException(400, str(e)) from e
                except InvalidGrammarError as e:
                    raise HTTPException(400, f"Invalid grammar: {e}") from e
                except RuntimeError as e:
                    # Same fault attribution as /v1/chat/completions, including not
                    # claiming the model will reload.
                    raise HTTPException(
                        503, f"Grammar validation failed: the model worker "
                        f"faulted ({e}).") from e

            # Count the prompt's tokens off the event loop: count_tokens is a native
            # tokenizer call.
            loop = asyncio.get_running_loop()
            try:
                prompt_tokens = await loop.run_in_executor(
                    None, engine.count_tokens, prompt)
            except PretokenizerUnsafeInputError as e:
                raise HTTPException(400, str(e)) from e

            engine, capacity = await _hs.fit_context_window(engine, prompt_tokens, None, [])
            if (isinstance(capacity, int) and capacity > 0
                    and isinstance(prompt_tokens, int) and prompt_tokens > capacity):
                reason = await loop.run_in_executor(
                    None, _hs.context_limit_reason, engine, capacity)
                raise HTTPException(
                    413, _hs.context_overflow_detail(prompt_tokens, capacity,
                                                     limit=reason))

            if req.stream:
                streaming_handoff = True
                return StreamingResponse(
                    _pin_engine(engine, _stream_sse_completion(
                        engine, messages, reported_model, sem,
                        audit=_caller_recorder(request), transcript=None,
                        pipeline=pipeline, ctx=ctx, prompt_tokens=prompt_tokens,
                        include_usage=include_usage(req),
                        echo=prompt if req.echo else None,
                        show_path=_hs.path_formatter(request), **gen_kwargs)),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                             **resolved_samplers.header()},
                )

            gen_error: Exception | None = None
            lp_records: list = []
            timing: dict = {}
            _hs._admit_generation(sem, engine)
            async with sem:
                # Cancelable on client disconnect: an aborted request releases the
                # per-model _inference_lock instead of generating to end-of-budget.
                # Backend errors map through the same table _complete uses; anything
                # else falls through to the generic backstop.
                try:
                    text = await _generate_full(engine, messages, request,
                                                timing=timing,
                                                on_logprobs=lp_records.extend,
                                                **gen_kwargs)
                except LoadBusyError:
                    raise
                except _hs._BACKEND_ERROR_TYPES as e:
                    raise HTTPException(_hs.backend_error_status(e), str(e)) from e
                except RuntimeError as e:
                    # A generation failure: not enough free VRAM for this prompt, a
                    # conversation that outgrew n_ctx_max, or a native decode error.
                    # Catches only RuntimeError, not Exception, so a broken engine
                    # (AttributeError) and CancelledError still propagate.
                    from localm.debuglog import logger as _dbg
                    _dbg.exception("non-streaming completion generation failed")
                    gen_error = e
                    # The shared renderer also scrubs machine paths out of the
                    # text, which a model-load RuntimeError carries verbatim.
                    text = _hs.inference_error_text(e, _hs.path_formatter(request))

            generated = text
            stopped = False
            if gen_error is None and req.stop:
                text, stopped = apply_stop(text, req.stop)
            if gen_error is not None:
                finish_reason = "error"
            elif stopped:
                finish_reason = "stop"
            else:
                finish_reason = _hs._outcome(timing.get("outcome", {}),
                                             "finish_reason", engine)
            visible = text
            outcome = "error" if gen_error is not None else "success"
            if ctx is not None:
                ctx.outcome = outcome
            # The outlet controls the returned content on the non-streaming path,
            # except for a failed generation, whose error surfaces verbatim. Then
            # record the exchange (audit + transcript), exactly like chat.
            if gen_error is None and pipeline is not None and ctx is not None and pipeline.has("outlet"):
                text = await pipeline.run_outlet(text, messages, ctx)
            _audit_exchange(_caller_recorder(request), None, messages, text,
                            outcome=outcome)
            _hs._log_chat_reply(text, finish_reason=finish_reason)

            completion_tokens = await loop.run_in_executor(
                None, count_tokens_or_estimate, engine.count_tokens, text,
                "the generated text")
            _hs._record_generation_metrics(prompt_tokens, completion_tokens, None, None)
            ts  = int(time.time())
            cid = make_chunk_id()
            choice: dict[str, Any] = {
                "text": (prompt + text) if req.echo and gen_error is None else text,
                "index": 0,
                "finish_reason": finish_reason}
            if n_logprobs is not None:
                choice["logprobs"] = (
                    _hs.completion_text_logprobs(generated, lp_records, n_logprobs,
                                                 visible, changed=text != visible)
                    if gen_error is None else None)
            return {
                "id": cid,
                "object": "text_completion",
                "created": ts,
                "model": reported_model,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                **grammar_field(gen_error is None and bool(
                    timing.get("outcome", {}).get("grammar_dropped"))),
                **repeating_field(_hs._repeated_answer(
                    finish_reason, bool(timing.get("outcome", {}).get("repeating")), text)),
            }
        finally:
            if not streaming_handoff:
                _hs._unpin(engine)
