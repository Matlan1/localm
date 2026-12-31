# SPDX-License-Identifier: AGPL-3.0-or-later
"""Abstract backend interface shared by HF and GGUF backends."""

from __future__ import annotations

import contextlib
import contextvars
import threading
from abc import ABC, abstractmethod
from typing import Any, Callable, Iterator, Optional


#: What a message carries for the server's own record of it, and no model gets.
MESSAGE_NOTES = frozenset({"origin", "user_spans", "again", "turns", "learn"})


def without_notes(messages: list[dict]) -> list[dict]:
    """*messages* as a backend and its chat template get them, without MESSAGE_NOTES."""
    return [{k: v for k, v in m.items() if k not in MESSAGE_NOTES}
            if not MESSAGE_NOTES.isdisjoint(m) else m for m in messages]


class UnsupportedInputError(ValueError):
    """Raised when a backend is handed input it cannot process - for example an
    image attached to a text-only model - instead of silently dropping it.

    A backend raises this so the caller can report the problem; a silently
    discarded image leaves the model answering about a picture it never
    received.
    """


class VisionInputError(UnsupportedInputError):
    """Raised when a vision-capable model could not process THIS image or prompt,
    as opposed to not supporting images at all.

    A subclass, so every existing ``except UnsupportedInputError`` handler (the
    CLI's vision guidance, the RAG plugin, http_engine) catches it too.

    It must not be a bare ``RuntimeError``: the GGUF worker's dispatch loop lets
    an escaping exception KILL the process, because an escaping exception there
    means a native fault that left the model in an unknown state (see
    ``_runner.py``'s chat_stream branch). Every failure the mtmd vision prefill
    (``MtmdContext.tokenize`` / ``eval_media_chunk``) reports is the opposite of that - a native call that RETURNED NORMALLY with a
    status code localm itself checked - so the model is unharmed and the request
    should fail, not the worker.
    """


class ImageLimitError(VisionInputError):
    """Raised when an attached image, or the images of one request together, are
    over localm's size or count limits, or in a format localm does not decode.
    The routes answer it with 413; the model and worker are unharmed."""


class AudioInputError(UnsupportedInputError):
    """Raised when an attached audio clip cannot be used: it is malformed,
    undecodable, in a format no installed decoder reads, or outside the
    accepted size and duration limits. The message never contains the clip's
    data. Reported per request; the GGUF worker keeps serving."""


class AudioDecodeUnavailable(AudioInputError):
    """Raised when an attached audio clip is in a format no installed decoder
    reads (anything but WAV without the voice extra): the clip may be fine, the
    build has no decoder for it. Reported per request; the GGUF worker keeps
    serving."""


EMPTY_RAW_PROMPT_MESSAGE = (
    "The prompt is empty and this model adds no start token, so there is "
    "nothing to continue. Send some prompt text.")


RAW_PROMPT_UNSUPPORTED_MESSAGE = (
    "This model's backend cannot continue a raw prompt (text without the chat "
    "template). Use /v1/chat/completions, or a GGUF or Transformers model.")


class ImageDecodeUnavailable(UnsupportedInputError):
    """Raised when an image cannot be decoded because Pillow is not installed,
    as opposed to the image or the model being at fault.

    A sibling of :class:`VisionInputError` rather than the same class: the CAUSE
    is different and so is the user-facing fix - nothing is wrong with the
    picture, the build simply has no image decoder. It shares the
    :class:`UnsupportedInputError` parent for the recovery semantics documented
    there - the GGUF worker reports it as a per-request error and keeps serving,
    instead of treating an escaping exception as a native fault and tearing the
    process down.
    """


class InvalidGrammarError(ValueError):
    """Raised when a GBNF grammar string cannot be parsed by the native grammar
    engine, so the request can be rejected with a clean 400 up front.

    ``llama_sampler_init_grammar`` returns NULL for a malformed grammar, and
    adding that NULL sampler to the chain NULL-derefs at sample time (a native
    access violation). Surfacing the parse failure as this typed error keeps a
    malformed grammar from reaching the sampler at all, and keeps a per-request
    user error from disabling the feature for every other client.
    """


class TriggerValidatorUnavailableError(InvalidGrammarError):
    """Raised when a lazy-grammar trigger pattern could not be CHECKED - the
    validator's probe pool was saturated, or its daemon could not be spawned or
    reached - as opposed to the pattern having been checked and found unsafe.

    ``gbnf.validate_trigger_patterns`` caches a verdict per pattern for the whole
    process lifetime, so this outcome is NOT cached: recording "I could not ask"
    against a pattern would reject that pattern until restart for a reason that
    had nothing to do with it.

    The request is still refused either way - a pattern that was not PROVEN safe
    must never reach the native sampler (see gbnf.py's module comment for what
    an unvalidated pattern can do there). What changes is the status: this maps
    to 503, because a saturated validator is a condition on THIS side of the
    wire that a retry can clear, while a genuine ``InvalidGrammarError`` is a
    400 the caller must fix.

    A SUBCLASS of ``InvalidGrammarError``, so every existing
    ``except InvalidGrammarError`` arm keeps catching it and no call site can
    silently start letting it escape as an opaque 500. Sites that want the
    sharper answer catch this first, and ``_BACKEND_ERROR_STATUS`` lists it
    BEFORE its parent - that table's order is load-bearing and has its own test.
    """


class GrammarUnsupportedError(ValueError):
    """Raised when a grammar was requested but this backend cannot constrain
    generation with one at all, so the request is refused instead of answered
    with unconstrained text the caller believes is grammar-conformant.

    NOT an :class:`InvalidGrammarError`: the grammar is fine, the BACKEND is the
    limitation, and reporting this as "Invalid grammar" would send the caller to
    fix a grammar that has nothing wrong with it.

    NOT an :class:`UnsupportedInputError` either, even though the name fits:
    ``cli/chat.py``'s ``except UnsupportedInputError`` arm DISCARDS the exception
    message and prints vision-capability guidance in its place (see the ordering
    comment there), so inheriting from it would make a grammar refusal surface as
    advice about picking a vision model. It is a sibling of
    :class:`InvalidGrammarError` under ``ValueError``, which keeps the recovery
    semantics honest at every existing handler.
    """


class ChatTemplateMissingError(ValueError):
    """Raised when a chat request reaches a model whose tokenizer defines no chat
    template, so the conversation cannot be turned into a prompt for it.

    Typically a base (non-chat) checkpoint. localm refuses rather than invent a
    template, since a wrong one silently degrades every answer.

    A ValueError subclass carried across IPC as a typed error, for the reason
    given on :class:`ContextCapacityExceededError`: the check runs before any
    native call, so the loaded model is unharmed and the worker keeps serving
    (embeddings and token counts still work).

    NOT an :class:`UnsupportedInputError`: ``cli/chat.py`` replaces that arm's
    message with vision guidance, which would be wrong here.
    """


class EmbedBatchTooLargeError(ValueError):
    """Raised when an ``/v1/embeddings`` request against an HF-backed model
    exceeds the configured per-request text-count or character-count cap
    (see ``HFBackend.embed``, ``hf_embed_max_texts``, ``hf_embed_max_chars``),
    so the request can be rejected with a clean, fast 413 up front.

    ``HFBackend.embed()`` loops over texts one at a time with no batching (or,
    for a sentence-transformer model, batches with no truncation at all),
    against a model that is always loaded full bf16/fp32. An oversized batch has
    no native bound of its own - only the generous ``hf_embed_timeout_s``.
    """


class ContextCapacityExceededError(ValueError):
    """Raised when a prompt or conversation exceeds the model's maximum context
    capacity or leaves insufficient room for generation under the configured ceiling.

    A ValueError subclass, carried across IPC as a typed error: the GGUF and HF
    worker dispatch loops treat an uncaught exception as an unrecoverable native
    fault that left the model in an unknown state, which kills the worker process
    and evicts the loaded model from memory/VRAM. An oversized prompt is checked
    in pure Python before native generation begins, so the loaded model is
    unharmed and the worker keeps serving other requests without a reload.
    """


class PretokenizerUnsafeInputError(ValueError):
    """Raised when text would be handed to one of llama.cpp's pre-tokenizer
    regexes that aborts the process on it, so the request is refused up front.

    A GGUF's ``tokenizer.ggml.pre`` selects the regex list ``unicode_regex_split``
    runs. Several of those regexes throw ``std::regex_error`` on a long run of
    characters from one character class; the throw is rethrown by ``unicode.cpp``
    and caught by nothing between there and Python, so the worker dies with an
    uncaught native fault instead of returning. ``pretokenizer_guard.check_text``
    detects the input in pure Python before it reaches native code and raises
    this instead.

    A ValueError subclass carried across IPC as a typed error, for the reason
    given on :class:`ContextCapacityExceededError`: the check runs before any
    native call, so the loaded model is unharmed and the worker keeps serving.
    """


class ModelRefusedError(RuntimeError):
    """A load refusal that is the expected answer for the file or folder it was
    given (an unsupported format, a model that is not a chat model, a damaged
    file), not a defect in localm. The message is final and is shown as-is;
    the CLI prints it as a refusal and exits 1 without offering a bug report.

    A load error class with a ``notice_code`` names the reason a GUI load notice
    shows for it; its ``notice_detail`` is the short technical finding shown with
    that reason ("" for none)."""

    notice_code = "refused"

    def __init__(self, message: str = "", *, detail: str = "") -> None:
        super().__init__(message)
        self.notice_detail = detail


class ChosenCardMissingError(ModelRefusedError):
    """No graphics card the person chose can take the load: every one is missing
    (``discover.missing_cards_refusal``) or llama.cpp can use none (``discover.unusable_choice_refusal``)."""

    notice_code = "card_missing"


class CustomCodeRefusedError(ModelRefusedError):
    """A model folder asks to run Python bundled inside it (``auto_map``) while
    ``hf_trust_remote_code`` is off. ``code`` names the refusal for a caller that
    shows the fix; ``setting`` is the config key that allows it."""

    code = "custom_code"
    notice_code = "custom_code"
    setting = "hf_trust_remote_code"


class LoadFailedError(RuntimeError):
    """A load failed for a reason no other load error class names. ``notice_detail``
    is the reason alone, for a load notice."""

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(message)
        self.notice_detail = detail


class RuntimeMissingError(RuntimeError):
    """A load failed because no llama.cpp runtime is installed."""

    notice_code = "runtime_missing"


class RuntimeBrokenError(RuntimeError):
    """A load failed because the installed llama.cpp runtime could not be started."""

    notice_code = "runtime_broken"

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(message)
        self.notice_detail = detail


class NotEnoughMemoryError(RuntimeError):
    """A load failed, or was refused, for lack of graphics or system memory."""

    notice_code = "no_memory"

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(message)
        self.notice_detail = detail


class RuntimeCrashError(RuntimeError):
    """The model worker process died while loading a model."""

    notice_code = "crash"

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(message)
        self.notice_detail = detail


class SplitModelIncompleteError(FileNotFoundError):
    """A load refused because a part of a split GGUF is missing."""

    notice_code = "files_missing"

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(message)
        self.notice_detail = detail


class WorkerDiedError(RuntimeError):
    """The model worker process exited during a reply. The runner has already
    logged the phase it died in, so callers that drop the model instance do not
    log the same failure again at error level. ``before_reply`` is True when it
    died before the reply's first token: creating a new context for the
    request, or in its prefill. ``exit_reason`` is the decoded exit code and
    ``fault_text`` the captured native fault trace ("" when none)."""

    def __init__(self, message: str, before_reply: bool = False, exit_reason: str = "",
                 fault_text: str = "") -> None:
        super().__init__(message)
        self.before_reply = before_reply
        self.exit_reason = exit_reason
        self.fault_text = fault_text


class ModelFileDamagedError(ModelRefusedError):
    """Raised by a load when llama.cpp refused to read the model file itself
    because its contents are malformed or incomplete. The message names the
    file and quotes the native reader's reason."""

    notice_code = "damaged"


class ModelFileUnreadableError(ModelRefusedError):
    """Raised by a load when llama.cpp could not open the model file at all
    (no read permission for this account, or another program holds it open).
    The message names the file and the operating system's reason."""

    notice_code = "unreadable"


class ModelNeedsNewerRuntimeError(ModelRefusedError):
    """Raised by a load when the llama.cpp runtime refused the model for
    something it does not know (an architecture, tokenizer, pre-tokenizer or
    tensor type newer than the runtime). The message names what is missing,
    the runtime in use and the one this localm ships."""

    notice_code = "newer_runtime"


class ModelFileNeedsReconversionError(ModelRefusedError):
    """Raised by a load when llama.cpp refused a tensor of the model file for its
    weight scale (a quantised tensor stored without the scale this runtime
    requires, or in a type that cannot take one). Only a re-converted file
    loads. The message names the file and the tensor."""

    notice_code = "reconvert"


class PretokenizerUnusableModelError(ModelRefusedError):
    """Raised by a load when the model declares a pre-tokenizer whose safe
    input bound falls inside ordinary prose, so the model could not hold a
    conversation and is refused up front instead of loaded.

    ``pretokenizer_guard.load_refusal`` decides it and writes the message.
    Raised from the parent's pre-load header read when the GGUF declares the
    pre-tokenizer within the bounded read, and otherwise from the worker's own
    metadata read after the native load, carried across IPC as a typed error.

    A RuntimeError subclass, so every load path reports it the way it reports
    any other load failure, with this message and no repair advice appended.
    """

    notice_code = "unsupported"


_STREAM_STOP: contextvars.ContextVar[Optional[Callable[[], bool]]] = (
    contextvars.ContextVar("localm_stream_stop", default=None))

_STALL_LIMITS: contextvars.ContextVar[bool] = (
    contextvars.ContextVar("localm_stall_limits", default=True))


@contextlib.contextmanager
def no_stall_limits():
    """Within the block, a stream this thread or task reads is never ended for
    being slow: a backend's first-token and between-token limits do not apply
    to it. A worker process that exits still ends it."""
    token = _STALL_LIMITS.set(False)
    try:
        yield
    finally:
        _STALL_LIMITS.reset(token)


def stall_limits_apply() -> bool:
    """False inside a :func:`no_stall_limits` block, and in work started
    through :func:`carry_stall_limits` from one."""
    return _STALL_LIMITS.get()


def stall_limit_seconds(key: str, default: float) -> float:
    """The stall limit config *key* sets, in seconds: *default* when unset,
    ``math.inf`` (no limit) for 0 or inside a :func:`no_stall_limits` block. A
    value that is not a number, or is negative, is logged as a warning and
    *default* is used."""
    import math

    if not stall_limits_apply():
        return math.inf
    from localm.config import load_config
    raw = load_config().get(key)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = -1.0
    if isinstance(raw, bool) or value < 0 or math.isnan(value):
        from localm.debuglog import logger
        logger.warning("%s is set but not a valid number of seconds (%r); using the "
                       "default %.0fs", key, raw, default)
        return default
    return math.inf if value == 0 else value


def carry_stall_limits(fn):
    """*fn* for another thread: called from inside a :func:`no_stall_limits`
    block, the returned callable runs *fn* inside a block of its own. Outside
    one it is *fn* itself."""
    if stall_limits_apply():
        return fn

    def run(*args, **kwargs):
        with no_stall_limits():
            return fn(*args, **kwargs)
    return run


class PerThread:
    """An instance attribute each thread sees separately while *when(instance)*
    is true (always, without *when*): a thread reads the value it last set on
    that instance; a thread that never set one reads the value last set by any
    thread, or *default* when none was set. While *when(instance)* is false it
    is one shared value: the last one set by any thread.

    For per-reply results (a finish reason, drafting figures) on a backend
    that answers several requests at once, each on its own thread."""

    def __init__(self, default: Any = None,
                 when: Optional[Callable[[Any], bool]] = None) -> None:
        self.default = default
        self.when = when
        self.name = ""

    def _separate(self, obj: Any) -> bool:
        return self.when is None or bool(self.when(obj))

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @staticmethod
    def _state(obj: Any) -> threading.local:
        state = obj.__dict__.get("_per_thread")
        if state is None:
            state = obj.__dict__.setdefault("_per_thread", threading.local())
        return state

    def __get__(self, obj: Any, owner: Optional[type] = None) -> Any:
        if obj is None:
            return self
        if self._separate(obj):
            state = self._state(obj)
            if hasattr(state, self.name):
                return getattr(state, self.name)
        return obj.__dict__.get("_per_thread_latest", {}).get(self.name, self.default)

    def __set__(self, obj: Any, value: Any) -> None:
        if self._separate(obj):
            setattr(self._state(obj), self.name, value)
        obj.__dict__.setdefault("_per_thread_latest", {})[self.name] = value


@contextlib.contextmanager
def stream_stop_check(check: Callable[[], bool]):
    """Publish *check* for the stream the caller iterates inside this block, in
    this thread. A backend that waits a long time without reaching a ``yield``
    (a GGUF diffusion language model) polls it through
    :func:`stream_stop_requested` and stops the generation once it returns True;
    every other backend ignores it."""
    token = _STREAM_STOP.set(check)
    try:
        yield
    finally:
        _STREAM_STOP.reset(token)


def published_stream_stop_check() -> Optional[Callable[[], bool]]:
    """The check :func:`stream_stop_check` published on this thread, or None."""
    return _STREAM_STOP.get()


def stream_stop_requested() -> bool:
    """True when the check published by :func:`stream_stop_check` asks the
    current stream to stop. False when none is published; a check that raises
    is logged at debug and read as False."""
    check = _STREAM_STOP.get()
    if check is None:
        return False
    try:
        return bool(check())
    except Exception:
        from localm.debuglog import logger
        logger.debug("stream stop check raised (read as not stopping)", exc_info=True)
        return False


# Text that ends a reply on every backend, beside the model's own
# end-of-generation tokens: some models do not register their end-of-turn token
# as one. A role header or a turn marker inside a reply starts another message,
# so the reply ends there. Each backend splits them per model with
# split_stop_strings.
STOP_STRINGS: frozenset = frozenset({
    "<|im_end|>",       # ChatML  (Mistral, Qwen, etc.)
    "<end_of_turn>",    # Gemma 1-3
    "<turn|>",          # Gemma 4
    "<|eot_id|>",       # Llama 3
    "<|eom_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "</s>",             # LLaMA 1/2
    "<|endoftext|>",    # GPT-2 / StarCoder
    "[/INST]",          # Mistral v1 instruct
    "<|end|>",          # Phi
    "<|role_end|>",     # Ling / LLaDA-MoE
    "<|im_user|>",      # Kimi: a role marker in a reply starts another message
    "<|im_assistant|>",
    "<|im_system|>",
})

# A harmony (gpt-oss) vocabulary ends a reply with these end-of-generation
# tokens; "<|end|>" there ends one message of a reply, not the reply.
HARMONY_EOG_TEXTS = ("<|return|>", "<|call|>")

MAX_STOP_LEN: int = max(len(s) for s in STOP_STRINGS)


def model_stop_strings(tokenizer) -> frozenset:
    """The stop strings for the model behind *tokenizer* (``encode(text,
    add_bos=False)`` and ``is_eog(token)``): ``STOP_STRINGS`` without "<|end|>"
    when every ``HARMONY_EOG_TEXTS`` entry tokenizes to a single
    end-of-generation token. Never raises; a tokenizer error keeps
    ``STOP_STRINGS`` and is logged."""
    try:
        for text in HARMONY_EOG_TEXTS:
            ids = tokenizer.encode(text, add_bos=False)
            if len(ids) != 1 or not tokenizer.is_eog(ids[0]):
                return STOP_STRINGS
    except Exception as exc:
        from localm.debuglog import logger
        logger.warning("stop strings: the tokenizer could not encode the harmony "
                       "end markers (%s: %s); keeping every stop string",
                       type(exc).__name__, exc)
        return STOP_STRINGS
    return STOP_STRINGS - {"<|end|>"}


def split_stop_strings(tokenizer, stops: frozenset,
                       template: Optional[str]) -> tuple[frozenset, frozenset]:
    """``(stop_token_ids, text_stops)`` for a model: each entry of *stops*
    that tokenises (control tokens parsed) to exactly one token is matched as
    that token id; one that does not stays a text stop only when *template*
    (the model's chat template) contains it, or when *template* is None.
    Never raises; a tokenizer error keeps every entry of *stops* as text and is
    logged.
    See test_a_marker_written_as_prose_does_not_end_the_reply."""
    ids: set = set()
    text: set = set()
    try:
        for s in stops:
            enc = tokenizer.encode(s, add_bos=False)
            if len(enc) == 1:
                ids.add(enc[0])
            elif template is None or s in template:
                text.add(s)
    except Exception as exc:
        from localm.debuglog import logger
        logger.warning("stop strings: the tokenizer could not encode them (%s: %s); "
                       "every stop string is matched as text", type(exc).__name__, exc)
        return frozenset(), frozenset(stops)
    return frozenset(ids), frozenset(text)


def filtered_stream(pieces: Iterator[str], stops: frozenset = STOP_STRINGS,
                    on_stop: Optional[Callable[[], None]] = None) -> Iterator[str]:
    """*pieces* passed through up to the first entry of *stops* in the
    accumulated text; that entry and everything after it are dropped, and
    *on_stop* (when given) is called.

    The last ``MAX_STOP_LEN - 1`` characters are held back, because a stop
    string may straddle two pieces (an end-of-turn marker like <|im_end|> is
    often several tokens); they are released once no stop string can start in
    them, or at the end of the stream."""
    buf = ""
    hold = MAX_STOP_LEN - 1
    for piece in pieces:
        buf += piece
        stop_idx = -1
        for stop in stops:
            idx = buf.find(stop)
            if idx != -1 and (stop_idx == -1 or idx < stop_idx):
                stop_idx = idx
        if stop_idx != -1:
            if stop_idx > 0:
                yield buf[:stop_idx]
            if on_stop is not None:
                on_stop()
            return
        safe = max(0, len(buf) - hold)
        if safe > 0:
            yield buf[:safe]
            buf = buf[safe:]
    if buf:
        yield buf


class RerankInputError(ValueError):
    """Raised when a rerank request cannot be scored as given (a query that
    alone fills the model's context window).

    A ValueError subclass carried across IPC as a typed error, for the reason
    given on :class:`ContextCapacityExceededError`: the check runs before any
    native decode, so the loaded model is unharmed and the worker keeps serving.
    """


class RerankerHeadMissingError(RuntimeError):
    """Raised when a model declared for reranking carries no classifier head
    (neither a ``cls`` nor a ``cls.output`` tensor), so its output would be an
    arbitrary pooled embedding value rather than a relevance score."""


class UnsupportedModelRoleError(ModelRefusedError):
    """Raised by a load when the file is a model localm cannot chat with (a
    speculative-decoding draft head, an encoder-decoder model, an audio codec,
    a text-to-speech model, an image or video checkpoint). The message says
    which and is reported as-is, with no runtime-repair advice appended."""

    notice_code = "unsupported"


class ModelNeedsConversionError(UnsupportedModelRoleError):
    """A load refused because the model file holds weight types that have to be
    converted before llama.cpp can read them."""

    notice_code = "needs_conversion"


class AdapterLoadError(ModelRefusedError):
    """Raised by a load when a LoRA adapter attached to the model cannot be
    applied: its architecture differs from the base's, its file is missing or
    unreadable, or the native loader rejected it. The message names the adapter
    and the reason (the native loader's own text when it refused) and is
    reported as-is, with no runtime-repair advice appended. Carried across IPC
    as a typed load error."""


class ModelLoadCancelled(Exception):
    """Raised by ``load()`` when an in-flight model load was aborted because a
    newer model selection superseded it (preemptive model switching).

    This is NOT a failure: the user picked a different model while this one was
    still loading, so the native load is stopped mid-flight. Callers distinguish
    it from a real load error and report "superseded", not an error.
    """


# Shown when an image is attached to a model that cannot see images.
IMAGE_UNSUPPORTED_MESSAGE = (
    "This model cannot accept image input, so the attached image would be "
    "ignored. To chat about images, load a vision-capable HuggingFace-format "
    "model, or ensure you have a vision projector (.mmproj) loaded alongside "
    "your GGUF model."
)


def image_unsupported_message(processor_error: Optional[str] = None) -> str:
    """IMAGE_UNSUPPORTED_MESSAGE, or - when the checkpoint's processor failed to
    load - a message naming that failure instead (the model itself may be a
    vision model whose processor could not be built)."""
    if not processor_error:
        return IMAGE_UNSUPPORTED_MESSAGE
    return (
        "This model's image processor failed to load, so it is running "
        f"text-only and the attached image would be ignored: {processor_error}"
    )


# Shown when an audio clip is attached to a model that cannot take audio input.
AUDIO_UNSUPPORTED_MESSAGE = (
    "This model cannot accept audio input, so the attached audio would be "
    "ignored. To send audio, load a GGUF model whose projector (.mmproj) has an "
    "audio encoder, or a HuggingFace-format model with an audio processor."
)

# Emitted via on_status when a GPU vision encode fails and the request is
# retried on CPU.
VISION_CPU_FALLBACK_STATUS = (
    "GPU vision encode failed; retrying on CPU (this may take longer)..."
)

# Emitted via on_status when a GPU audio encode fails and the request is
# retried on CPU.
AUDIO_CPU_FALLBACK_STATUS = (
    "GPU audio encode failed; retrying on CPU (this may take longer)..."
)

# Emitted via on_status while a model is loaded (or reloaded after an unload)
# before it can answer.
LOADING_MODEL_STATUS = "Loading model..."
# While the llama.cpp runtime is being replaced.
REPLACING_RUNTIME_STATUS = "Waiting until the runtime is updated..."

# Emitted while a model is reloaded with a larger context window so a request
# fits it.
GROWING_CONTEXT_STATUS = "Reloading the model with a larger context window..."

# Emitted while a request waits for the model to finish other requests before
# it starts on this one.
WAITING_FOR_MODEL_STATUS = "Waiting for another request to finish..."


# Shown when a grammar is requested of a backend that cannot apply one. Names
# both routes out: a GGUF model has native grammar support, an HF model needs the
# optional extra that ships xgrammar.
GRAMMAR_UNSUPPORTED_MESSAGE = (
    "This model cannot constrain generation to a grammar, so the requested "
    "grammar would be ignored and the reply would not match it. Use a "
    "GGUF-format model (grammar support is built in), or install the grammar "
    "extra for HuggingFace-format models with: pip install 'localm[grammar]'"
)

# The same for a HuggingFace-format model that lacks nothing but the package. The GUI
# offers to install it by the first sentence.
GRAMMAR_PACKAGE_MISSING_MESSAGE = (
    "The package for grammars, xgrammar, is not installed. " + GRAMMAR_UNSUPPORTED_MESSAGE)


# Shown when the grammar extra is installed but xgrammar fails to load. A
# distinct string from GRAMMAR_UNSUPPORTED_MESSAGE above, which names a
# different recovery.
GRAMMAR_LOAD_FAILED_MESSAGE = (
    "The grammar extra is installed but xgrammar failed to load, so the "
    "requested grammar would be ignored and the reply would not match it. "
    "Update the extra with: pip install -U 'localm[grammar]', or use a "
    "GGUF-format model (grammar support is built in)."
)


# Raised after a reply that asked for a forced grammar when the grammar
# constraint failed while it was generated: by the GGUF backend, and by the
# HuggingFace backend.
GRAMMAR_FAILED_THIS_REPLY_HEAD = (
    "The grammar constraint failed while this reply was generated, so the reply "
    "does not follow the requested grammar. Grammar-constrained sampling is off for "
    "this model until localm restarts.")

GRAMMAR_FAILED_THIS_REPLY_MESSAGE = (
    GRAMMAR_FAILED_THIS_REPLY_HEAD
    + " Restart localm, or update the runtime with `localm setup-llama`.")

GRAMMAR_FAILED_THIS_REPLY_HF_MESSAGE = (
    GRAMMAR_FAILED_THIS_REPLY_HEAD
    + " Restart localm, or update the grammar extra with: "
    "pip install -U 'localm[grammar]'.")

# Shown when a grammar is requested of a GGUF model whose grammar sampler
# faulted earlier. Contains "would be ignored", which the GUI's web-tool retry
# matches on. See test_grammar_refusals_carry_the_retry_phrase.
GRAMMAR_FAULTED_MESSAGE = (
    "This model's llama.cpp runtime faulted while applying a grammar earlier, so "
    "grammar-constrained sampling is off for it until localm restarts: the "
    "requested grammar would be ignored and the reply would not match it. Restart "
    "localm, or update the runtime with `localm setup-llama`.")

# Shown when any grammar, lazy or forced, is requested of a diffusion language
# model. Contains "would be ignored", which the GUI's web-tool retry matches
# on. See test_grammar_refusals_carry_the_retry_phrase.
GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE = (
    "This model is a diffusion language model: it fills in its whole reply at "
    "once instead of token by token, so the requested grammar would be ignored "
    "and the reply would not match it. Use a regular chat model for "
    "grammar-constrained output."
)


# Shown when a LAZY grammar is requested of a backend that can constrain
# generation but cannot do it lazily. A distinct string from
# GRAMMAR_UNSUPPORTED_MESSAGE above, which names a different recovery.
GRAMMAR_LAZY_UNSUPPORTED_HEAD = (
    "A LAZY grammar (one that leaves generation unconstrained until a trigger "
    "pattern matches, then enforces the grammar from there) cannot be applied "
    "here, so the requested grammar would be ignored and the reply would not "
    "match it."
)

GRAMMAR_LAZY_UNSUPPORTED_MESSAGE = (
    GRAMMAR_LAZY_UNSUPPORTED_HEAD
    + " Use a GGUF-format model, whose native sampler implements lazy "
    "grammars, or resend without grammar_lazy to constrain the whole reply."
)

# Shown when a GGUF model's llama.cpp runtime lacks lazy grammar support. Starts
# with GRAMMAR_LAZY_UNSUPPORTED_HEAD, which is what the coder matches on.
GRAMMAR_LAZY_RUNTIME_OLD_MESSAGE = (
    GRAMMAR_LAZY_UNSUPPORTED_HEAD
    + " The llama.cpp runtime installed here is too old to apply lazy grammars: "
    "run 'localm setup-llama' to install a current one, or resend without "
    "grammar_lazy to constrain the whole reply."
)


# Shown when a LAZY grammar is requested with NO trigger patterns. A third,
# distinct string: coder/agent/context.py latches
# _lazy_grammar_confirmed_unsupported on a SUBSTRING match against
# GRAMMAR_LAZY_UNSUPPORTED_MESSAGE, so all three messages must stay mutually
# non-containing.
GRAMMAR_LAZY_NO_TRIGGERS_MESSAGE = (
    "A lazy grammar was requested with no trigger patterns, so nothing could ever "
    "switch the grammar on and the reply would not match it. Send grammar_triggers "
    "alongside grammar_lazy, or resend without grammar_lazy to constrain the whole "
    "reply."
)


def messages_contain_image(messages: list[dict]) -> bool:
    """True if any message carries an ``image_url`` content part.

    Operates on the plain-dict OpenAI message shape used between the server and
    the backends, so it is safe to call before a model is loaded.
    """
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def messages_contain_audio(messages: list[dict]) -> bool:
    """True if any message carries an ``input_audio`` content part, in the
    plain-dict OpenAI message shape used between the server and the backends."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    return True
    return False


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"
_HARMONY_ASSISTANT = "<|start|>assistant"
_HARMONY_FINAL = "<|channel|>final<|message|>"
_GEMMA4_THOUGHT_OPEN = "<|channel>thought\n"
_GEMMA4_THOUGHT_CLOSE = "<channel|>"


def no_think_prompt(prompt: str, template: Optional[str]) -> str:
    """Return *prompt* (a rendered chat prompt ending in the assistant
    generation prefix) with the start of the reply prefilled so a reasoning
    model answers without its reasoning channel.

    ``<think>``-style models get an empty ``<think></think>`` block:

    - A prompt that already ends in an empty think block is returned unchanged.
    - A prompt whose generation prefix opens ``<think>`` has that block closed
      empty.
    - Otherwise the empty block is appended only when *template* (the chat
      template source) mentions ``<think>``.

    Channel formats:

    - Harmony (gpt-oss): a prompt ending in the ``<|start|>assistant``
      generation prefix gets ``<|channel|>final<|message|>``, so the reply is
      the final-channel answer with no analysis message before it.
    - Gemma 4: a prompt ending in an open ``<|channel>thought\\n`` has that
      channel closed empty.

    Any other prompt is returned unchanged, so a model with none of these
    conventions is never fed one.
    """
    import re
    if re.search(r"<think>\s*</think>\s*$", prompt):
        return prompt
    m = re.search(r"<think>\s*$", prompt)
    if m:
        return prompt[:m.start()] + _EMPTY_THINK_BLOCK
    if prompt.endswith(_HARMONY_ASSISTANT):
        return prompt + _HARMONY_FINAL
    if prompt.endswith(_GEMMA4_THOUGHT_OPEN):
        return prompt + _GEMMA4_THOUGHT_CLOSE
    if template and "<think>" in template:
        return prompt + _EMPTY_THINK_BLOCK
    return prompt


def thinking_prompt(prompt: str, template: Optional[str], thinking: Optional[bool]) -> str:
    """*prompt* (a rendered chat prompt ending in the assistant generation prefix) for a
    reply with *thinking*: False as :func:`no_think_prompt` says, None unchanged. True
    opens a ``<think>`` block for the reply when *template* (the chat template source)
    has one that ``enable_thinking`` switches, unless the prompt ends in a think block,
    open or closed, already."""
    import re
    if thinking is False:
        return no_think_prompt(prompt, template)
    if (thinking and template and _THINK_OPEN in template and "enable_thinking" in template
            and not re.search(r"<think>\s*(</think>\s*)?$", prompt)):
        return prompt + _THINK_OPEN + "\n"
    return prompt


def reply_opener_of(prompt: str, grammar: Optional[str] = None,
                    takes: Optional[Callable[[str, str], bool]] = None) -> str:
    """``"<think>"`` when the rendered chat *prompt* ends inside an open
    ``<think>`` block (only white space after its last ``<think>``), so the
    reply starts in the reasoning; else ``""``.

    *grammar* is one that holds the reply from its first token; pass None for a lazy
    one. Under it the answer is ``""`` unless the reply can close the block: the grammar
    has a ``</think>`` and no ``<think>`` of its own, or *takes* (grammar, text: whether
    a reply under that grammar may start with that text) says so of ``</think>``."""
    _head, sep, tail = prompt.rpartition(_THINK_OPEN)
    if not sep or tail.strip():
        return ""
    if grammar and not (_THINK_CLOSE in grammar and _THINK_OPEN not in grammar
                        or takes is not None and takes(grammar, _THINK_CLOSE)):
        return ""
    return _THINK_OPEN


class BaseBackend(ABC):
    """Loaded model that can stream chat completions."""

    # Whether this backend class can ever handle images (warrants loading the
    # model to find out for sure). GGUF is text-only; HF may be multimodal.
    can_be_multimodal: bool = False

    # What a load says about the context size it was given; empty for nothing.
    context_note: str = ""

    # Called when a load is made once more because another program took graphics memory.
    on_load_again: Optional[Callable[[], None]] = None

    @property
    def supports_images(self) -> bool:
        """True when this backend, in its current state, can actually see
        images. Default False; multimodal backends override this."""
        return False

    @property
    def can_embed(self) -> bool:
        """True when :meth:`embed` returns embeddings of this backend's own
        loaded model. Default False, so ``Engine.embed`` serves a backend that
        does not declare it through the dedicated on-device embedder instead of
        calling an :meth:`embed` that raises."""
        return False

    @property
    def supports_audio(self) -> bool:
        """True when this backend, in its current state, can actually take
        audio input. Default False; multimodal backends override this."""
        return False

    @property
    def supports_grammar(self) -> bool:
        """True when this backend, in its current state, can actually constrain
        generation to a GBNF grammar.

        Default False, and the default matters: a capability answers DENY when
        nobody declared it, so a new backend inherits the safe answer. A backend
        that cannot constrain generation must not produce unconstrained output
        the caller has no way to distinguish from a grammar-conformant answer.

        To offer grammar, set this True; overriding :meth:`validate_grammar` on
        top of that is optional and only buys an UP-FRONT rejection of a
        malformed grammar.
        """
        return False

    @property
    def supports_raw_prompt(self) -> bool:
        """True when :meth:`chat_stream` takes ``raw_prompt``: a prompt
        tokenised as given, with no chat template. Default False: a backend
        that never declared it is refused a raw completion rather than
        answering it as a chat turn."""
        return False

    @property
    def supports_logprobs(self) -> bool:
        """True when this backend, in its current state, can report the log
        probability of each generated token and its most likely alternatives
        (``chat_stream``'s *logprobs* and *on_logprobs*). Default False: a
        backend that never declared it is refused the request rather than
        answering without them."""
        return False

    @property
    def supports_mtp(self) -> bool:
        """True when this backend has active Multi-Token Prediction (MTP) heads
        loaded for speculative drafting. Default False."""
        return False

    def unsupported_sampling(self, options: dict) -> list:
        """The names of the sampling *options* (``{name: value}`` for ``min_p``,
        ``presence_penalty``, ``frequency_penalty`` and the fields of the optional
        samplers in use, ``samplers.Resolution.values``) this backend cannot apply, in
        order. Default: all of them, so a backend that never declared support
        refuses them rather than generating as if they were not set."""
        return list(options)

    def sampler_refusal(self, names: list) -> Optional[str]:
        """The whole message for optional samplers *names* that
        :meth:`unsupported_sampling` listed, when something other than the model
        is the cause; None otherwise."""
        return None

    def validate_grammar(self, grammar: Optional[str], *, lazy: bool = False) -> None:
        """Check *grammar* against this backend before generation starts.

        Base behaviour, which every backend inherits unless it overrides:

        - no grammar requested: nothing to do.
        - grammar requested and :attr:`supports_grammar` is False: raise
          :class:`GrammarUnsupportedError`, so the request is refused with a
          reason rather than silently answered with unconstrained text.
        - grammar requested and the backend declares support but cannot
          pre-parse it: no-op. Deferring to generation time is a real, chosen
          behaviour (see ``GgufBackend.validate_grammar``'s busy-worker branch),
          not a silent drop - the constraint IS applied, it is only the early
          rejection of a malformed string that is skipped.

        A concrete method rather than an optional attribute: an absent method
        cannot say "I cannot do this", it can only be missing, and every caller
        then has to guess what missing meant.

        *lazy* says the caller asked for LAZY semantics (unconstrained until a
        trigger pattern matches, grammar enforced from there). The base does NOT
        consult a lazy capability flag, and there is no ``supports_lazy_grammar``
        alongside :attr:`supports_grammar`: the GGUF backend cannot probe its own
        lazy support cheaply or safely. ``_api.has_lazy_grammar()`` RAISES
        RuntimeError rather than returning False when no runtime is provisioned,
        and when one IS provisioned it answers only by loading llama.dll into the
        calling process - in the server parent that is the doomed combination the
        whole spawn-worker isolation exists to avoid (see
        ``_loader.native_lib_loaded``). Only a backend that can PROVE it cannot
        do lazy overrides this and refuses - see ``HFBackend.validate_grammar``,
        whose answer rests on a static fact about xgrammar rather than on a probe.

        Staying silent HERE costs earliness, not honesty. GGUF's sampler build
        RAISES :class:`GrammarUnsupportedError` when it cannot apply the lazy
        grammar, instead of dropping it and generating unconstrained text (see
        ``llamacpp/llama.py``'s ``_build_sampler``), and that type survives the
        worker IPC as a tagged envelope, so the caller still gets a 400 naming
        the real problem - one request later than an up-front check would have,
        and never a reply that quietly does not match the grammar.
        """
        if not grammar:
            return
        if not self.supports_grammar:
            raise GrammarUnsupportedError(GRAMMAR_UNSUPPORTED_MESSAGE)

    @abstractmethod
    def load(self) -> None:
        """Load the model into memory (possibly onto GPU).

        May raise :class:`ModelLoadCancelled` if a cancel event installed via
        :meth:`set_load_cancel` is set during the load (preemptive switching).
        """

    def preflight(self) -> None:  # noqa: B027
        """Raise the refusals this backend can decide from the model's files and the
        config alone, with no VRAM reading and no worker. The default refuses nothing.
        ``load()`` runs it first; ``switch_engine`` runs it before it frees room for a
        load."""

    def set_load_cancel(self, event) -> None:  # noqa: B027
        """Install a ``threading.Event`` that, when set during ``load()``, aborts
        the load mid-flight (raising :class:`ModelLoadCancelled`).

        Best-effort: the default is a no-op, so a backend that cannot abort a
        partial load simply runs to completion. The GGUF backend honours it via
        llama.cpp's native load progress callback. ``None`` clears it.
        """

    @abstractmethod
    def unload(self) -> None:
        """Free GPU/CPU memory."""

    @abstractmethod
    def chat_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        grammar: Optional[str] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        thinking: Optional[bool] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        cache_prompt: bool = True,
        samplers: Optional[dict] = None,
    ) -> Iterator[str]:
        """
        Yield text tokens one at a time.

        Parameters
        ----------
        grammar:
            Optional GBNF/EBNF grammar string.  When provided, the sampler masks
            tokens that would violate the grammar at the current parse position,
            so output is structurally valid by construction.  The GGUF backend
            uses llama.cpp's native grammar sampler; the HF backend uses xgrammar
            (the optional ``[grammar]`` extra) and falls back to unconstrained
            generation if it is not installed.  Use ``localm.inference.gbnf`` for
            pre-built grammars.
        seed:
            RNG seed for reproducible generation.  GGUF: passed to the sampler.
            HF: sets ``torch.manual_seed`` before generating.
        on_status:
            Optional, best-effort stage callback.  A backend may call it zero or
            more times before the first yielded token with one of the English
            strings in ``localm.inference.protocol.STATUS_CODE_BY_TEXT`` (for
            example ``"Processing prompt..."`` or ``"Encoding image (GPU)..."``)
            or with :data:`VISION_CPU_FALLBACK_STATUS`.  A caller matches on
            these strings, or on ``STATUS_CODE_BY_TEXT``'s stable id for the
            ones present there.  Backends and transports must not let an
            exception raised by this callback interrupt generation.
        thinking:
            ``False`` asks a reasoning model to answer without its reasoning
            channel (see :func:`no_think_prompt`), ``True`` asks a model whose
            template can switch it to reason; ``None`` leaves the model's
            default.  A model with no ``<think>``, harmony or Gemma 4
            convention is unaffected.
        samplers:
            The optional samplers in use (``samplers.Resolution.values``), passed
            only when there are any and only to a backend whose
            :meth:`unsupported_sampling` lists none of them.
        min_p, presence_penalty, frequency_penalty:
            OpenAI sampling options, passed only when the caller set them and
            only to a backend whose :meth:`unsupported_sampling` does not list
            them.  ``presence_penalty`` subtracts a fixed amount from the logit
            of every token already generated, ``frequency_penalty`` that amount
            times how often it was generated.
        cache_prompt:
            ``False`` asks a backend that keeps a prompt cache to compute this
            reply from a full prefill into an emptied cache, with no other
            reply decoding beside it, so the reply depends only on the request.
            A backend without a prompt cache ignores it.

        A backend whose :attr:`supports_raw_prompt` is True also takes
        ``raw_prompt``: the whole prompt as text, tokenised as given (the
        tokenizer's own start token added when the model asks for one) with no
        chat template and no reasoning-channel edit; *messages* and *thinking*
        are then not read. Passed only when the caller asked for a raw
        completion. An empty prompt that tokenises to nothing raises
        :class:`UnsupportedInputError` with ``EMPTY_RAW_PROMPT_MESSAGE``.

        A backend whose :attr:`supports_logprobs` is True also takes
        ``logprobs`` (0 to 20 alternatives per token) and ``on_logprobs``, a
        callable given lists of ``(token_bytes, logprob, ((alt_bytes,
        alt_logprob), ...))`` records, one per generated token in order, each
        before the text that holds the token is yielded. They are passed only
        when the caller asked for log probabilities.
        """

    @property
    @abstractmethod
    def loaded(self) -> bool:
        """True once load() has completed successfully."""

    def count_tokens(self, text: str) -> int:
        """
        Return the number of tokens in *text* as tokenised by this model.

        The base implementation uses a chars-÷-4 heuristic when the backend
        has not overridden this method (e.g. subprocess fallback or when the
        model is not yet loaded).  Concrete backends should override this with
        their actual tokenizer for precise counts.
        """
        return max(1, len(text) // 4)

    def count_messages_tokens_exact(self, messages: list[dict]) -> Optional[int]:
        """The token count of *messages* with the model's own tokenizer and chat
        template, waiting behind a live generation for it when need be; None
        when only an estimate is possible (the base: no exact tokenizer, a model
        not loaded, or a count that failed). Never an estimate."""
        return None

    def count_messages_tokens(self, messages: list[dict]) -> int:
        """
        Return the estimated number of tokens in a list of structured messages,
        including chat template formatting.  Subclasses should override this
        with their actual tokenizer and chat template for precise counts.
        """
        text = " ".join(
            m.get("content") if isinstance(m.get("content"), str)
            else " ".join(p.get("text", "") for p in (m.get("content") or [])
                          if p.get("type") == "text")
            for m in messages
        )
        return self.count_tokens(text)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Return embedding vectors for a list of texts.

        Raises ``NotImplementedError`` by default - not all models support
        embedding.  For quality embeddings, use a dedicated embedding model
        (nomic-embed, bge-*, e5-*); a chat/instruct model makes poor ones.
        """
        raise NotImplementedError(
            "This backend does not support embedding.  "
            "Load a dedicated embedding model (e.g. nomic-embed-text)."
        )
