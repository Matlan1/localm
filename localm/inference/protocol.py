# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenAI-compatible request / response types (multimodal-aware)."""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal, NamedTuple, Optional, Union

from pydantic import BaseModel, Field, StrictBool, field_validator, model_validator

from localm.inference import samplers
from localm.inference.backends.base import (
    AUDIO_CPU_FALLBACK_STATUS, GROWING_CONTEXT_STATUS, LOADING_MODEL_STATUS,
    REPLACING_RUNTIME_STATUS, VISION_CPU_FALLBACK_STATUS, WAITING_FOR_MODEL_STATUS)
from localm.inference.stop_sequences import normalize_stop


# ------------------------------------------------------------------ #
#  Request content parts                                               #
# ------------------------------------------------------------------ #

class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ImageUrl(BaseModel):
    url: str          # "data:image/jpeg;base64,..." or http URL
    detail: str = "auto"


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageUrl


class InputAudioData(BaseModel):
    data: str         # base64-encoded audio
    format: str = "wav"


class AudioPart(BaseModel):
    type: Literal["input_audio"]
    input_audio: InputAudioData


ContentPart = Annotated[
    Union[TextPart, ImagePart, AudioPart],
    Field(discriminator="type"),
]

MessageContent = Union[str, list[ContentPart]]


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: MessageContent = ""
    # The model's reasoning, separated from the visible answer. Present only on
    # assistant responses when the model emitted a <think> block; ignored on
    # input. Clients that do not know the field ignore it.
    reasoning_content: Optional[str] = None
    # Function calls the assistant made, as OpenAI ``tool_calls`` entries
    # (``id``, ``type``, ``function.name``, ``function.arguments``). On a request
    # message they are earlier calls; on a response they are the model's calls.
    tool_calls: Optional[list[dict[str, Any]]] = None
    # Character ranges of ``content`` that came from an untrusted source, as
    # ``[[start, end], ...]``. The backend tokenises those ranges with
    # special-token parsing off. Optional and additive: a client that omits it
    # gets exactly the previous behaviour.
    #
    # A range can only DISABLE special-token parsing over part of the sender's
    # own prompt, never enable it, so a wrong or hostile value degrades that
    # request's own output and cannot weaken anyone else's. Values are clamped
    # to the content length when applied.
    untrusted_spans: Optional[list[list[int]]] = None
    # Set when the client, not the user, wrote this message. "tool": a web tool
    # event (a search result, a page read, a control note) the GUI sends as
    # user-role text only so strict chat templates keep user/assistant
    # alternation. "client": text the client generated itself, such as the
    # GUI's compaction "Summarise the following conversation ..." prompt. The
    # server leaves a marked row out of what it treats as the user's own words:
    # the memory recall query and the audit user line.
    # Optional and additive: a client that omits it gets exactly the previous
    # behaviour. Request-only, so a response message never carries it.
    origin: Optional[Literal["tool", "client"]] = Field(default=None, exclude=True)
    # Ranges of a string ``content`` the user wrote, as ``[[start, end], ...]``
    # in Unicode code points, on a user message the client merged from the
    # user's text and text it added (web results, knowledge excerpts, an
    # attached document, a continue note). The server then treats only those
    # ranges as the user's own words (``user_written_text``); an empty list
    # means none of it. Request-only and optional: a message without it is the
    # user's words in full.
    user_spans: Optional[list[list[int]]] = Field(default=None, exclude=True)
    # True on the last user message when the client sent it before: for a reply made
    # anew, or for the next round of a web search. The memory does not learn from it
    # twice. Request-only and optional.
    again: Optional[bool] = Field(default=None, exclude=True)
    # On the last user message: the names (``turn``) under which the page stores the
    # messages that are answered now, a list of up to 20 texts. Anything else is ignored.
    turns: Any = Field(default=None, exclude=True)

    @field_validator("role", mode="before")
    @classmethod
    def _developer_is_system(cls, v):
        """OpenAI's ``developer`` role is read as ``system``."""
        return "system" if v == "developer" else v

    @field_validator("content", mode="before")
    @classmethod
    def _null_content_is_empty(cls, v):
        """An assistant message that only calls functions may send ``content: null``."""
        return "" if v is None else v

    def text_only(self) -> str:
        """Flatten content to plain text (discards media)."""
        if isinstance(self.content, str):
            return self.content
        return " ".join(p.text for p in self.content if isinstance(p, TextPart))

    def images(self) -> list:
        """Return PIL Images decoded from all image_url parts."""
        from localm.inference.media import decode_image_url
        if isinstance(self.content, str):
            return []
        return [
            decode_image_url(p.image_url.url)
            for p in self.content
            if isinstance(p, ImagePart)
        ]

    def audios(self) -> list:
        """Return (audio_array, sample_rate) tuples decoded from audio parts."""
        from localm.inference.media import decode_audio
        if isinstance(self.content, str):
            return []
        return [
            decode_audio(p.input_audio.data, p.input_audio.format)
            for p in self.content
            if isinstance(p, AudioPart)
        ]


# ------------------------------------------------------------------ #
#  Chat completion request                                             #
# ------------------------------------------------------------------ #

class EmbeddingRequest(BaseModel):
    """OpenAI /v1/embeddings request."""
    # None, not "localm": "localm" is truthy, so it must not also be the
    # field's own default, or an omitted field is indistinguishable from an
    # explicit "localm" request.
    model: Optional[str] = None
    input: Union[str, list[str]]      # single text or batch
    encoding_format: str = "float"    # "float" (JSON array) or "base64"
                                      # (base64 little-endian float32 buffer)


class RerankDocument(BaseModel):
    """A document object in a rerank request: ``{"text": "..."}``."""
    text: str


class RerankRequest(BaseModel):
    """Jina / Cohere style /v1/rerank request."""
    # None when the request names no model.
    model: Optional[str] = None
    query: str
    documents: list[Union[str, RerankDocument]] = Field(min_length=1)
    top_n: Optional[int] = Field(None, ge=1)
    return_documents: bool = False


class SamplingFields(BaseModel):
    """OpenAI sampling and output fields shared by chat and text completions.

    Each is either applied or refused with a 400 naming it; none is silently
    ignored (see ``localm.inference.openai_compat``)."""
    presence_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0, allow_inf_nan=False)
    frequency_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0, allow_inf_nan=False)
    # Drops tokens whose probability is below min_p times the top token's.
    min_p: Optional[float] = Field(None, ge=0.0, le=1.0, allow_inf_nan=False)
    # The optional samplers (localm.inference.samplers), with the names and
    # meanings of llama.cpp's server. All are off unless set.
    dry_multiplier: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    dry_base: Optional[float] = Field(None, allow_inf_nan=False)
    dry_allowed_length: Optional[int] = Field(None, ge=0, le=2147483647)
    dry_penalty_last_n: Optional[int] = Field(None, ge=-1, le=2147483647)
    dry_sequence_breakers: Optional[list[str]] = None
    top_n_sigma: Optional[float] = Field(None, allow_inf_nan=False)
    typical_p: Optional[float] = Field(None, ge=0.0, le=1.0, allow_inf_nan=False)
    xtc_probability: Optional[float] = Field(None, ge=0.0, le=1.0, allow_inf_nan=False)
    xtc_threshold: Optional[float] = Field(None, ge=0.0, le=1.0, allow_inf_nan=False)
    dynatemp_range: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    dynatemp_exponent: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    adaptive_target: Optional[float] = Field(None, le=1.0, allow_inf_nan=False)
    adaptive_decay: Optional[float] = Field(None, ge=0.0, le=0.99, allow_inf_nan=False)
    mirostat: Optional[int] = Field(None, ge=0, le=2)
    mirostat_tau: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    mirostat_eta: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    # ``{"include_usage": true}`` adds a final chunk with empty ``choices`` and
    # the usage, before ``[DONE]``.
    stream_options: Optional[Any] = None
    # Choices per request: only 1 is served.
    n: Optional[int] = None
    logit_bias: Optional[Any] = None

    @model_validator(mode="before")
    @classmethod
    def _off_samplers_have_no_values(cls, data):
        return samplers.without_unused_companions(data) if isinstance(data, dict) else data

    @field_validator("dry_sequence_breakers")
    @classmethod
    def _breakers_are_usable(cls, v):
        problem = None if v is None else samplers.breakers_problem(v)
        if problem:
            raise ValueError(problem)
        return v


class CompletionRequest(SamplingFields):
    """OpenAI /v1/completions (raw text completion) request."""
    # None, not "localm": "localm" is truthy, so a request that OMITS this
    # field would be indistinguishable from one explicitly asking for the
    # "localm" sentinel, and `req.model or engine.display_name` below would
    # never fall through to the model that actually answered.
    model: Optional[str] = None
    # One prompt; a list holding exactly one string is accepted too.
    prompt: Union[str, list[Any]]
    stream: bool = False
    # True: the reply starts with the prompt.
    echo: bool = False
    # As on ChatRequest.
    load_model: Optional[bool] = None
    best_of: Optional[int] = None
    logprobs: Optional[int] = None
    suffix: Optional[str] = None
    # A request-level cap is >= 1, or 0 for "no request cap" (read as omitted:
    # the configured default applies). A negative value is refused.
    max_tokens: Optional[int] = Field(None, ge=1)
    # True: without a cap in the request the reply has none, whatever the configured
    # default. It ends when the model stops or its context is full.
    no_reply_limit: bool = False

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _zero_max_tokens_is_omitted(cls, v):
        """0 is the same request as an omitted max_tokens."""
        return _zero_cap_as_omitted(v)
    # allow_inf_nan=False: stdlib json parses the bare NaN/Infinity tokens, and
    # a non-finite temperature/top_p/penalty would flow straight into the native
    # sampler; it is rejected with a 422 instead.
    temperature: Optional[float] = Field(None, allow_inf_nan=False)
    top_p: Optional[float] = Field(None, allow_inf_nan=False)
    top_k: Optional[int] = None
    repeat_penalty: Optional[float] = Field(None, allow_inf_nan=False)
    grammar: Optional[str] = None
    # Lazy grammar: unconstrained until the output matches a trigger pattern,
    # then the grammar enforces (text-or-tool). Requires grammar_triggers.
    grammar_lazy: bool = False
    grammar_triggers: Optional[list[str]] = None
    seed: Optional[int] = None
    # False: the reply is computed from a full prefill into an emptied KV cache,
    # alone, so it depends only on this request (GGUF models). Only a JSON boolean
    # is accepted.
    cache_prompt: StrictBool = True
    # Text that ends the reply when generated: one string or a list. The reply
    # is cut before the first match and finish_reason is "stop".
    stop: Optional[list[str]] = None

    @field_validator("stop", mode="before")
    @classmethod
    def _stop_sequences(cls, v):
        """Accept one string or a list of strings; reject anything else."""
        return normalize_stop(v)


def _zero_cap_as_omitted(v):
    """``None`` for a reply cap of 0 (an int or a float equal to 0, not a
    bool), else *v* unchanged. The engine reads a cap <= 0 as unlimited, so 0
    never reaches it."""
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0:
        return None
    return v


class SamplerOptions(BaseModel):
    """How a chat request wants its samplers handled. ``use_saved`` adds the sampler
    values saved in Settings where the request names none of that sampler;
    ``skip_unsupported`` leaves out what the model cannot run instead of a 400.
    ``saved_thinking`` false keeps the ``thinking`` setting out of what ``use_saved``
    adds, so the model does what it does by itself."""
    use_saved: bool = False
    skip_unsupported: bool = False
    saved_thinking: bool = True


class ChatRequest(SamplingFields):
    # None, not "localm": "localm" is truthy, so it must not also be the
    # field's own default, or an omitted field is indistinguishable from an
    # explicit "localm" request.
    model: Optional[str] = None
    messages: list[Message]
    sampler_options: Optional[SamplerOptions] = None
    stream: bool = False
    # A request cap is >= 1, or 0 for "no request cap" (read as omitted: the
    # configured default applies); temperature/top_p/penalty must be finite (a
    # non-finite value reaches the native sampler).
    max_tokens: Optional[int] = Field(None, ge=1)
    # The current OpenAI name for max_tokens.
    max_completion_tokens: Optional[int] = Field(None, ge=1)
    # As on CompletionRequest.
    no_reply_limit: bool = False

    @field_validator("max_tokens", "max_completion_tokens", mode="before")
    @classmethod
    def _zero_max_tokens_is_omitted(cls, v):
        """0 is the same request as an omitted cap."""
        return _zero_cap_as_omitted(v)
    # {"type": "text" | "json_object" | "json_schema", ...}: the reply is
    # constrained to JSON (a schema) by a grammar.
    response_format: Optional[Any] = None
    # "none" turns a reasoning model's thinking off; other levels leave the
    # model's default.
    reasoning_effort: Optional[str] = None
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = None
    # Refused with a 400 when set: features localm does not serve.
    functions: Optional[Any] = None
    function_call: Optional[Any] = None
    audio: Optional[Any] = None
    modalities: Optional[Any] = None
    web_search_options: Optional[Any] = None
    temperature: Optional[float] = Field(None, allow_inf_nan=False)
    top_p: Optional[float] = Field(None, allow_inf_nan=False)
    top_k: Optional[int] = None
    repeat_penalty: Optional[float] = Field(None, allow_inf_nan=False)
    grammar: Optional[str] = None  # GBNF grammar string for constrained sampling
    # Lazy grammar: unconstrained until the output matches a trigger pattern,
    # then the grammar enforces (text-or-tool). Requires grammar_triggers.
    grammar_lazy: bool = False
    grammar_triggers: Optional[list[str]] = None
    seed: Optional[int] = None     # RNG seed for reproducible generation
    # False: the reply is computed from a full prefill into an emptied KV cache,
    # alone, so it depends only on this request (GGUF models). Only a JSON boolean
    # is accepted.
    cache_prompt: StrictBool = True
    # Text that ends the reply when generated: one string or a list. The reply
    # is cut before the first match and finish_reason is "stop".
    stop: Optional[list[str]] = None
    # OpenAI function tools and how the model may use them: "auto" (default when
    # tools are given), "none", "required", or {"type": "function", "function":
    # {"name": ...}}. Calls come back in message.tool_calls (delta.tool_calls
    # when streaming) with finish_reason "tool_calls".
    tools: Optional[Any] = None
    tool_choice: Optional[Any] = None
    # False: the reply holds at most one call and ends there.
    parallel_tool_calls: Optional[bool] = None
    # Capabilities the answering model must have, e.g. ["tool_use"]. Consulted
    # ONLY when no model is pinned: with an explicit `model`, a gap is reported
    # and the pinned model still answers. Vision and context length need no
    # entry here - both are derived from the request itself (an image part, the
    # prompt's size).
    required_capabilities: Optional[list[str]] = None
    # Whether `model` is a pin. Unset: a named model is pinned and an absent,
    # empty or "localm" one is not. False: `model` names the preferred model,
    # which routing may replace when it lacks something this request needs.
    # True: whatever answers is never replaced, named or not.
    pin_model: Optional[bool] = None
    # Tokens the answering model's trained context window must hold. Combined
    # with the window the prompt's own size implies; the larger one applies.
    min_context: Optional[int] = Field(None, ge=1)
    # Tokens of context the answering model's loaded window should hold. A
    # model whose window is smaller is reloaded with a larger one when its
    # settings allow. Does not affect which model answers.
    context_reserve: Optional[int] = Field(None, ge=1)
    # The autoswitch mode (off, image, ask, loaded, auto, eager) this one request
    # is routed under, in place of the ``model_autoswitch`` setting. Unset: the
    # setting applies. Like the setting, it only matters to a request that is not
    # pinned.
    model_autoswitch: Optional[str] = None
    # True: when the model routing would use needs the user's yes first (loading
    # it unloads a model the user chose, runs it on the CPU only, or its fit
    # cannot be measured), it is used without asking. For a caller with nobody
    # to ask, such as a background indexing job. A model that would read its
    # weights from disk is still not used. When loading it unloads a model that
    # is answering a request or was used in the last two minutes, the request
    # gets a 503 with Retry-After and the X-Localm-Model-In-Use header naming
    # that model, and nothing is loaded. The model the user chose stays the one
    # an unnamed request resolves to. Like model_autoswitch, it only matters to
    # a request that is not pinned.
    route_without_asking: Optional[bool] = None
    # False: only a loaded model, or one another LocaLM answers with, answers this
    # request. Without one it gets a 409 and nothing is loaded.
    load_model: Optional[bool] = None
    # Chat-template switches. Only ``enable_thinking`` is applied: false asks a
    # reasoning model to answer without its reasoning channel. Other keys are
    # accepted and ignored.
    chat_template_kwargs: Optional[dict[str, Any]] = None

    @field_validator("stop", mode="before")
    @classmethod
    def _stop_sequences(cls, v):
        """Accept one string or a list of strings; reject anything else."""
        return normalize_stop(v)

    @field_validator("chat_template_kwargs")
    @classmethod
    def _enable_thinking_is_boolean(cls, v):
        """Reject an ``enable_thinking`` value that is neither a boolean nor
        null."""
        flag = None if v is None else v.get("enable_thinking")
        if flag is not None and not isinstance(flag, bool):
            raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")
        return v

    @field_validator("model_autoswitch")
    @classmethod
    def _known_autoswitch_mode(cls, v):
        """Normalise to one of the autoswitch modes, rejecting any other value
        instead of reading it as the default. Imported lazily like the
        capability check below."""
        if v is None:
            return v
        from localm.inference.capability_routing import AUTOSWITCH_MODES, coerce_autoswitch_mode
        mode = coerce_autoswitch_mode(v)
        if mode is None:
            raise ValueError(f"unknown model_autoswitch {v!r}; expected any of "
                             f"{list(AUTOSWITCH_MODES)}")
        return mode

    @field_validator("required_capabilities")
    @classmethod
    def _known_capabilities(cls, v):
        """Reject an unrecognised capability name instead of ignoring it.

        A typo that silently routed nowhere would look identical to "no
        installed model qualifies", so the caller would never learn the name was
        wrong. Imported lazily: the capability module pulls in the registry, and
        this module is imported at server start."""
        if v is None:
            return v
        from localm.model_manager.capabilities import BOOLEAN_CAPABILITIES
        unknown = [c for c in v if c not in BOOLEAN_CAPABILITIES]
        if unknown:
            raise ValueError(
                f"unknown capability {unknown}; "
                f"expected any of {list(BOOLEAN_CAPABILITIES)}")
        return v


# ------------------------------------------------------------------ #
#  Responses                                                           #
# ------------------------------------------------------------------ #

class ChoiceDelta(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    # Streamed reasoning tokens, routed out of `content`. A delta carries one
    # or the other; clients that do not know the field ignore it.
    reasoning_content: Optional[str] = None
    # Complete calls, each with its ``index`` in the reply (see Message.tool_calls).
    tool_calls: Optional[list[dict[str, Any]]] = None
    status: Optional[str] = None
    # Stable id for `status` (see STATUS_CODE_BY_TEXT), for a client that
    # localizes the status text instead of displaying it verbatim. None when
    # `status` is not one of the known strings.
    status_code: Optional[str] = None
    # The values of a status whose text is built from parameters (see
    # StatusText), keyed by the placeholder names of its localized text.
    status_args: Optional[dict[str, str]] = None


class StatusText(str):
    """A status string built from parameters, carrying its stable ``code`` and
    the ``args`` it was built from, so a client can localize it although its
    text is not a key of STATUS_CODE_BY_TEXT. Compares and prints as its
    English text."""

    code: str
    args: dict[str, str]

    def __new__(cls, text: str, code: str, args: dict[str, str]) -> StatusText:
        obj = super().__new__(cls, text)
        obj.code = code
        obj.args = dict(args)
        return obj

    def __reduce__(self):
        return (StatusText, (str(self), self.code, self.args))


def status_code_of(text: str) -> Optional[str]:
    """The stable code of status *text*: a StatusText's own code, otherwise its
    STATUS_CODE_BY_TEXT entry, otherwise None."""
    code = getattr(text, "code", None)
    return code if isinstance(code, str) else STATUS_CODE_BY_TEXT.get(text)


# Emitted while the prompt is tokenized and evaluated, before the first token.
PROCESSING_PROMPT_STATUS = "Processing prompt..."


# Seconds between two prompt-progress statuses of one reply.
PREFILL_PROGRESS_INTERVAL_S = 5.0


def prefill_progress_status(done: int, total: int) -> StatusText:
    """The status for a prompt *done* of *total* tokens into its evaluation."""
    args = {"done": str(done), "total": str(total)}
    return StatusText(f"Processing prompt... ({done} of {total} tokens)",
                      "processing_progress", args)


def prefill_layers_status(done: int, total: int) -> StatusText:
    """The status for a prompt that has passed *done* of the model's *total*
    decoder layers."""
    args = {"done": str(done), "total": str(total)}
    return StatusText(f"Processing prompt... (layer {done} of {total})",
                      "processing_layers", args)

# Emitted by the SSE route while it summarises older messages to fit the
# context window, before the reply starts.
COMPACTING_STATUS = "Compacting conversation..."

# Emitted by the SSE route while the memory plugin looks up memories for the
# turn, before the reply starts.
RECALLING_MEMORY_STATUS = "Recalling memories..."

# Emitted by the SSE route while the model says what a message wants remembered, before the
# reply starts.
CHECKING_MEMORY_STATUS = "Checking what to remember..."

# Emitted by the SSE route while the embedding model memory recall needs is
# downloaded for the first time, before the reply starts.
DOWNLOADING_EMBEDDER_STATUS = "Downloading the embedding model..."

# Emitted by the SSE route while chat-pipeline inlet hooks run, before the
# reply starts.
RUNNING_CHAT_HOOKS_STATUS = "Running chat plugins..."

# Emitted by the SSE route while a requested grammar is checked against the
# model, before the reply starts.
CHECKING_GRAMMAR_STATUS = "Checking grammar..."


# Status for a model load that went ahead partly on the CPU or reading its
# weights from disk, sent once the load commits.
LOAD_DEGRADED_STATUS = ("'{model}' runs partly from disk or the CPU ({offloaded} of "
                        "{total} layers fully on the GPU): expect slow generation; free "
                        "memory or pick a smaller model")

# Status for a request whose context window could not grow to what it needs.
WINDOW_SHORT_STATUS = ("The context window could not grow: it holds {have} tokens "
                       "and this request wanted {wanted}; free memory or pick a "
                       "smaller model for a longer one")


# Follows an answer that ended because its context window could not grow, where
# the client gets the answer as plain text only.
CUT_SHORT_NOTE = ("(This answer was cut short: there was not enough free memory for a "
                  "larger context window.)")

# Follows a reply that was ended because it only repeated itself, in the terminal and where
# the client gets the answer as plain text only.
REPEATED_NOTE = "stopped - the same text came again and again"


def load_degraded_status(model: str, offloaded, total,
                         read_gb: Optional[float] = None,
                         free_gb: Optional[float] = None) -> StatusText:
    """LOAD_DEGRADED_STATUS for *model* with *offloaded* of *total* layers on
    the GPU (``"?"`` when the backend did not report them), as a StatusText
    with code ``load_degraded`` and args ``model``, ``offloaded`` and
    ``total``. The English text also says how much the load reads from disk
    against how much memory is free when *read_gb* and *free_gb* are given."""
    args = {"model": model,
            "offloaded": "?" if offloaded is None else str(offloaded),
            "total": "?" if total is None else str(total)}
    text = LOAD_DEGRADED_STATUS.format(**args)
    if read_gb is not None and free_gb is not None:
        text += (f" (the CPU reads {read_gb:.1f} GB of weights with {free_gb:.1f} GB "
                 "of memory free, so they are read from disk until they are in memory)")
    return StatusText(text, "load_degraded", args)


KV_IN_RAM_STATUS = ("The KV cache of this {tokens}-token context is kept in system RAM: "
                    "it does not fit the GPU memory free for localm, so replies run "
                    "slower, often at half speed or less. A shorter conversation or "
                    "closing other programs that use the GPU brings full speed back")


def kv_in_ram_status(tokens: int) -> StatusText:
    """KV_IN_RAM_STATUS for a context of *tokens* tokens whose KV cache was
    placed in system RAM, as a StatusText with code ``kv_in_ram`` and arg
    ``tokens``."""
    args = {"tokens": f"{int(tokens):,}"}
    return StatusText(KV_IN_RAM_STATUS.format(**args), "kv_in_ram", args)


LAST_LOAD_TIME = ". The last load of this model took {seconds} s"


EVICTED_RELOAD_STATUS = ("Windows moved {mib} MB of the model's GPU memory to system RAM, "
                         "which slows replies; reloading the model to bring it back, with "
                         "more video memory kept free from now on")


def evicted_reload_status(mib: int, seconds: Optional[float] = None) -> StatusText:
    """EVICTED_RELOAD_STATUS for a reload of a model of which a context
    creation pushed *mib* MB out of VRAM, as a StatusText with code
    ``evicted_reload`` and arg ``mib``. With *seconds* above 0, the time the
    model's last load took, the text ends with LAST_LOAD_TIME, the code
    is ``evicted_reload_timed`` and the args also carry ``seconds``, rounded
    to whole seconds."""
    args = {"mib": f"{int(mib):,}"}
    text = EVICTED_RELOAD_STATUS.format(**args)
    if seconds is None or seconds <= 0:
        return StatusText(text, "evicted_reload", args)
    args["seconds"] = str(max(1, round(seconds)))
    return StatusText(text + LAST_LOAD_TIME.format(seconds=args["seconds"]),
                      "evicted_reload_timed", args)


VRAM_TAKEN_STATUS = ("Another program is using video memory this model was using, so Windows "
                     "moved {mib} MB of the model to system RAM and replies run slower "
                     "while it is there")


def vram_taken_status(mib: int) -> StatusText:
    """VRAM_TAKEN_STATUS for a model of which *mib* MB moved out of VRAM when
    another program's video memory use lowered this process's budget, as a
    StatusText with code ``vram_taken`` and arg ``mib``."""
    args = {"mib": f"{int(mib):,}"}
    return StatusText(VRAM_TAKEN_STATUS.format(**args), "vram_taken", args)


def window_short_status(have: int, wanted: int) -> StatusText:
    """WINDOW_SHORT_STATUS for a window of *have* tokens when the request
    wanted *wanted*, as a StatusText with code ``window_short`` and args
    ``have`` and ``wanted``."""
    args = {"have": str(have), "wanted": str(wanted)}
    return StatusText(WINDOW_SHORT_STATUS.format(**args), "window_short", args)


# Stable ids for the status strings backends pass to on_status(), keyed by the
# exact English text. `status` always carries the English text for CLI, MCP,
# and any other client that does not know the code.
STATUS_CODE_BY_TEXT: dict[str, str] = {
    PROCESSING_PROMPT_STATUS: "processing",
    "Generating response...": "generating",
    "Encoding image...": "encoding_image",
    "Encoding image (GPU)...": "encoding_image_gpu",
    "Encoding image (CPU)...": "encoding_image_cpu",
    VISION_CPU_FALLBACK_STATUS: "vision_cpu_retry",
    "Encoding audio (GPU)...": "encoding_audio_gpu",
    "Encoding audio (CPU)...": "encoding_audio_cpu",
    AUDIO_CPU_FALLBACK_STATUS: "audio_cpu_retry",
    WAITING_FOR_MODEL_STATUS: "waiting",
    COMPACTING_STATUS: "compacting",
    LOADING_MODEL_STATUS: "loading_model",
    GROWING_CONTEXT_STATUS: "growing_context",
    REPLACING_RUNTIME_STATUS: "replacing_runtime",
    RECALLING_MEMORY_STATUS: "recalling_memory",
    CHECKING_MEMORY_STATUS: "checking_memory",
    DOWNLOADING_EMBEDDER_STATUS: "downloading_embedder",
    RUNNING_CHAT_HOOKS_STATUS: "chat_hooks",
    CHECKING_GRAMMAR_STATUS: "checking_grammar",
}

# Stable ids of the statuses whose text is built from parameters (sent as a
# StatusText), each with the names of the ``status_args`` it carries.
STATUS_ARGS_BY_CODE: dict[str, tuple[str, ...]] = {
    "loading_beside": ("model", "resident"),
    "loading_routed": ("model", "current", "needs", "caps"),
    "processing_progress": ("done", "total"),
    "processing_layers": ("done", "total"),
    "load_degraded": ("model", "offloaded", "total"),
    "window_short": ("have", "wanted"),
    "kv_in_ram": ("tokens",),
    "evicted_reload": ("mib",),
    "evicted_reload_timed": ("mib", "seconds"),
    "vram_taken": ("mib",),
}


# Stable ids of the statuses that call for a warning: a caller must be told
# each one, so a stream never drops one in favour of a later status. The chat
# page's WARN_STATUS_CODES lists the same codes.
WARN_STATUS_CODES: frozenset[str] = frozenset({
    "vision_cpu_retry", "audio_cpu_retry", "loading_beside",
    "load_degraded", "window_short", "kv_in_ram", "evicted_reload", "evicted_reload_timed",
    "vram_taken",
})


def is_warn_status(text: str) -> bool:
    """True when status *text* carries one of WARN_STATUS_CODES."""
    return status_code_of(text) in WARN_STATUS_CODES


class StreamChoice(BaseModel):
    index: int = 0
    delta: ChoiceDelta
    # {"content": [...]}: the log probabilities of this delta's content tokens,
    # when the request asked for them.
    logprobs: Optional[dict[str, Any]] = None
    finish_reason: Optional[str] = None


class MtpUsage(BaseModel):
    """Multi-Token Prediction for one reply.

    state is "on" (the reply speculated), "paused" (drafting was measured
    slower than one-token decoding and was paused for at least as many steps
    as it ran), "stopped" (it stopped partway, see reason), "off" (this reply
    could not draft at all: reason "image" for a turn with an image), "idle" (MTP is
    available but this reply drafted nothing) or "unavailable" (this model
    cannot speculate, see reason).
    """
    state: str
    drafted: int = 0                 # draft tokens sent to verification
    accepted: int = 0                # how many of them the model accepted
    paused_steps: int = 0            # steps run without drafting because it was slower
    reason: Optional[str] = None


class SpeculationUsage(BaseModel):
    """Speculative drafting for one reply, for any draft source.

    source is the draft source ("mtp", "ngram" or "draft"). state and the
    counts mean what they mean in MtpUsage; for ngram and draft, "unavailable"
    carries the model status as reason (e.g. "rewind-unsupported",
    "ngram-cannot-pay", "draft-cannot-pay"), "on" carries "draft-on-cpu" for a
    draft model on the CPU, and "idle" carries "not-paying" when the measured
    step costs held drafting back (for ngram without it, nothing in the reply
    matched earlier text).
    """
    source: str
    state: str
    drafted: int = 0
    accepted: int = 0
    paused_steps: int = 0
    reason: Optional[str] = None


class UsageInfo(BaseModel):
    prompt_tokens:     int = 0
    completion_tokens: int = 0
    total_tokens:      int = 0
    # localm extensions - OpenAI clients ignore unknown fields
    ttft_ms:        Optional[float] = None   # time to first generated token
    tokens_per_sec: Optional[float] = None   # completion tokens / generation time
    context_capacity: Optional[int] = None   # total tokens allowed in context
    mtp: Optional[MtpUsage] = None           # set when MTP is enabled for the model
    speculation: Optional[SpeculationUsage] = None  # set when a draft source is on


class ChatChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]
    usage: Optional[UsageInfo] = None

    @classmethod
    def token(cls, token: str, model: str, chunk_id: str, ts: int) -> ChatChunk:
        return cls(
            id=chunk_id,
            created=ts,
            model=model,
            choices=[StreamChoice(delta=ChoiceDelta(content=token))],
        )

    @classmethod
    def status_chunk(cls, text: str, model: str, chunk_id: str, ts: int) -> ChatChunk:
        return cls(
            id=chunk_id,
            created=ts,
            model=model,
            choices=[StreamChoice(delta=ChoiceDelta(
                status=str(text), status_code=status_code_of(text),
                status_args=getattr(text, "args", None)))],
        )

    @classmethod
    def done(
        cls,
        model: str,
        chunk_id: str,
        ts: int,
        usage: Optional[UsageInfo] = None,
        finish_reason: str = "stop",
    ) -> ChatChunk:
        return cls(
            id=chunk_id,
            created=ts,
            model=model,
            choices=[StreamChoice(delta=ChoiceDelta(), finish_reason=finish_reason)],
            usage=usage,
        )


class FullChoice(BaseModel):
    index: int = 0
    message: Message
    # {"content": [...]}: the log probabilities of the reply's content tokens,
    # when the request asked for them.
    logprobs: Optional[dict[str, Any]] = None
    finish_reason: str = "stop"
    # localm extension: the stop sequence that ended the reply, when one did.
    stop_sequence: Optional[str] = None


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[FullChoice]
    usage: Optional[UsageInfo] = None


# localm extension on a reply's response object (non-streaming) or its finish
# chunk (streaming): GRAMMAR_DROPPED when the reply was generated without the
# grammar the request carried, or that its tools compiled to. Absent when the
# grammar was applied or none was asked for, so a server that never sends it
# reads as "applied".
GRAMMAR_FIELD = "localm_grammar"
GRAMMAR_DROPPED = "dropped"


def grammar_field(dropped: bool) -> dict[str, str]:
    """``{GRAMMAR_FIELD: GRAMMAR_DROPPED}`` when *dropped*, else ``{}``."""
    return {GRAMMAR_FIELD: GRAMMAR_DROPPED} if dropped else {}


def grammar_dropped_in(body: Any) -> bool:
    """True when the response object or chunk *body* says its reply was
    generated without its grammar (:data:`GRAMMAR_FIELD`)."""
    return isinstance(body, dict) and body.get(GRAMMAR_FIELD) == GRAMMAR_DROPPED


# On the last chunk or the body of a reply that was ended because it only repeated itself:
# how many characters of its answer stand before the second round.
REPEATING_FIELD = "localm_repeating"


def repeating_field(answer: Optional[str]) -> dict[str, int]:
    """The field for a reply with *answer* that only repeated itself, ``{}`` for None."""
    if answer is None:
        return {}
    from localm.textnorm import first_round
    return {REPEATING_FIELD: len(first_round(answer))}


def repeating_in(body: Any) -> bool:
    """True when the response object or chunk *body* says its reply was ended because it
    only repeated itself (:data:`REPEATING_FIELD`)."""
    return isinstance(body, dict) and isinstance(body.get(REPEATING_FIELD), int)


def is_user_written(message: dict) -> bool:
    """True for a plain-dict chat *message* that holds words the user wrote:
    role ``user``, no ``origin`` marker, and ``user_spans`` not an empty
    list."""
    if message.get("role") != "user" or message.get("origin"):
        return False
    spans = message.get("user_spans")
    return not (isinstance(spans, list) and not spans)


class UserTurn(NamedTuple):
    """What the user said in one go: the messages that no reply separates, and the reply
    before the first of them ("" when there is none)."""
    parts: tuple[str, ...]
    reply: str

    @property
    def text(self) -> str:
        return "\n\n".join(self.parts)


def user_turns(messages) -> list[UserTurn]:
    """The user's turns in the plain-dict rows *messages*, in order. Rows the user did not
    write (``is_user_written``) and rows without text are left out."""
    turns: list[UserTurn] = []
    reply, goes_on = "", False
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if m.get("role") == "assistant":
            reply = content if isinstance(content, str) else " ".join(
                str(p.get("text", "")) for p in content if isinstance(p, dict)) if isinstance(content, list) else ""
            goes_on = False
        elif m.get("role") == "user" and is_user_written(m) and (text := user_written_text(m).strip()):
            if goes_on:
                turns[-1] = turns[-1]._replace(parts=(*turns[-1].parts, text))
            else:
                turns.append(UserTurn((text,), reply))
            reply, goes_on = "", True
    return turns


def user_written_text(message: dict) -> str:
    """The words the user wrote in a plain-dict user *message*.

    A string ``content`` with ``user_spans`` gives only those ranges, clamped to
    the content, in order, joined by a blank line; a malformed range is
    skipped. Otherwise a string content is returned whole and a list content
    gives its text parts joined by a space. "" when ``is_user_written`` is
    False."""
    if not is_user_written(message):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        spans = message.get("user_spans")
        if not isinstance(spans, list):
            return content
        n = len(content)
        parts = []
        for span in sorted((s for s in spans
                            if isinstance(s, (list, tuple)) and len(s) >= 2
                            and all(isinstance(v, int) for v in s[:2])),
                           key=lambda s: s[0]):
            start, end = max(0, min(span[0], n)), max(0, min(span[1], n))
            if end > start:
                parts.append(str(content[start:end]))
        return "\n\n".join(parts)
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content
                        if isinstance(p, dict) and p.get("type") == "text")
    return ""


def make_chunk_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"
