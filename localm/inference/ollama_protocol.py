# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Ollama wire format on top of localm's OpenAI-shaped chat path.

Pure translation, no I/O: request models, option and message mapping, the
NDJSON / JSON response builders and the SSE-to-NDJSON stream translator. ``routes/ollama.py`` owns the routes, auth and the calls
into the engine."""

from __future__ import annotations

import base64
import codecs
import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, AsyncIterator, Iterable, Optional, TypeGuard, Union

from pydantic import BaseModel, ConfigDict

from localm.inference import samplers
from localm.inference.json_schema_grammar import SchemaGrammarError, schema_to_grammar
from localm.inference.tool_calling import broken_call_text, whole_arguments

INFERENCE_POST_PATHS = frozenset(
    {"/api/chat", "/api/generate", "/api/embed", "/api/embeddings"})
SHOW_PATH = "/api/show"
READ_GET_PATHS = frozenset({"/api/tags", "/api/ps", "/api/version"})
COPY_PATH = "/api/copy"
MANAGEMENT_PATHS = frozenset({"/api/pull", "/api/push", "/api/create", "/api/delete"})
BLOBS_PREFIX = "/api/blobs/"

# Full route paths, matched with ``in``: a prefix would also exempt the GUI's
# /api/embedding/warmup from the origin guard.
CROSS_ORIGIN_OK_PATHS = INFERENCE_POST_PATHS | {SHOW_PATH}
OPEN_MODE_GET_PATHS = READ_GET_PATHS

class OllamaError(Exception):
    """A request the Ollama layer refuses; rendered as ``{"error": message}``."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# ------------------------------------------------------------------ #
#  Requests                                                            #
# ------------------------------------------------------------------ #

class OllamaMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Optional[str] = ""
    images: Optional[list[str]] = None
    thinking: Optional[str] = None
    tool_calls: Optional[list[Any]] = None
    tool_name: Optional[str] = None


class _Base(BaseModel):
    model_config = ConfigDict(extra="allow")
    # A LocaLM extension, as on ChatRequest.
    load_model: Optional[bool] = None
    model: Optional[str] = None
    options: Optional[dict[str, Any]] = None
    stream: Optional[bool] = None
    keep_alive: Optional[Union[float, int, str]] = None
    format: Optional[Union[str, dict[str, Any]]] = None
    # Any type, so a wrong one reaches thinking_requested() and its 400.
    think: Any = None


class OllamaChatRequest(_Base):
    messages: Optional[list[OllamaMessage]] = None
    tools: Optional[list[Any]] = None


class OllamaGenerateRequest(_Base):
    prompt: Optional[str] = None
    suffix: Optional[str] = None
    system: Optional[str] = None
    template: Optional[str] = None
    context: Optional[list[int]] = None
    raw: Optional[bool] = None
    images: Optional[list[str]] = None


class OllamaEmbedRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: Optional[str] = None
    input: Optional[Union[str, list[str]]] = None
    prompt: Optional[str] = None
    truncate: Optional[bool] = None
    dimensions: Optional[int] = None
    options: Optional[dict[str, Any]] = None
    keep_alive: Optional[Union[float, int, str]] = None


class OllamaShowRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: Optional[str] = None
    name: Optional[str] = None
    verbose: Optional[bool] = None


class OllamaCopyRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    source: Optional[str] = None
    destination: Optional[str] = None


def request_model_name(req: Any) -> str:
    """The model a request names (``model``, or the legacy ``name``); raises a
    400 when it names none."""
    name = (getattr(req, "model", None) or getattr(req, "name", None) or "").strip()
    if not name:
        raise OllamaError(400, "model is required")
    return name


def unknown_fields(req: BaseModel) -> list[str]:
    """Top-level request keys the models above do not define."""
    return sorted((req.model_extra or {}).keys())


_ZERO_DURATION = re.compile(r"^\s*0+(\.0+)?\s*(ns|us|µs|ms|s|m|h)?\s*$")


def unload_forced(req: BaseModel) -> bool:
    """Whether a load/unload request carries the localm extension field
    ``"force": true``, which lets a ``keep_alive: 0`` unload stop a model's
    requests in flight."""
    return (req.model_extra or {}).get("force") is True


def keep_alive_is_zero(value: Any) -> bool:
    """Whether a ``keep_alive`` value asks for an immediate unload."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return value == 0
    return isinstance(value, str) and bool(_ZERO_DURATION.match(value))


def _finite_number(value: Any) -> TypeGuard[float]:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and value == value and value not in (float("inf"), float("-inf")))


_OPTION_PASSTHROUGH = ("temperature", "top_p", "top_k", "repeat_penalty", "seed", "min_p",
                       "typical_p", "mirostat", "mirostat_tau", "mirostat_eta")


def options_to_fields(options: Optional[dict[str, Any]]
                      ) -> tuple[dict[str, Any], list[str], list[str]]:
    """Map Ollama ``options`` onto ChatRequest fields.

    Returns ``(fields, stop, ignored)``: *fields* are the OpenAI-shaped request
    fields, *stop* the stop sequences (sent as the request's ``stop``), and
    *ignored* the option names that have no localm equivalent. ``num_predict``
    maps to ``max_tokens`` when it is 1 or more and to ``no_reply_limit`` when it
    is negative (-1 "no cap", -2 "fill the context"); 0 leaves the configured
    default."""
    fields: dict[str, Any] = {}
    stop: list[str] = []
    ignored: list[str] = []
    for key, value in (options or {}).items():
        if value is None:
            continue
        if key in _OPTION_PASSTHROUGH:
            fields[key] = value
        elif key == "num_predict":
            if _finite_number(value) and value >= 1:
                fields["max_tokens"] = int(value)
            elif _finite_number(value) and value < 0:
                fields["no_reply_limit"] = True
        elif key == "stop":
            if isinstance(value, str):
                stop = [value]
            elif isinstance(value, list) and all(isinstance(s, str) for s in value):
                stop = [s for s in value if s]
            else:
                raise OllamaError(400, "options.stop must be a string or a list of strings")
        else:
            ignored.append(key)
    return fields, stop, sorted(ignored)


def format_to_grammar(fmt: Any) -> Optional[str]:
    """The GBNF grammar a ``format`` value asks for, or ``None`` for no format.

    ``"json"`` constrains the reply to a JSON object; a JSON-schema ``format``
    constrains it to that schema. A schema the grammar cannot enforce is a 400
    naming the keyword."""
    if fmt is None or fmt == "":
        return None
    if fmt == "json":
        return schema_to_grammar({"type": "object"})
    if isinstance(fmt, dict):
        try:
            return schema_to_grammar(fmt)
        except SchemaGrammarError as exc:
            raise OllamaError(400, f"format: {exc}") from None
    raise OllamaError(400, f"unsupported format {fmt!r}: expected \"json\"")


def thinking_requested(think: Any) -> Optional[bool]:
    """``think`` as ``enable_thinking``: ``None`` when unset, a bool when set
    (a level string such as "high" counts as on)."""
    if think is None:
        return None
    if isinstance(think, bool):
        return think
    if isinstance(think, str):
        if think.strip().lower() in ("", "false", "off", "none"):
            return False
        return True
    raise OllamaError(400, "think must be a boolean or a string")


def _sniff_mime(raw_head: bytes) -> str:
    if raw_head.startswith(b"\x89PNG"):
        return "image/png"
    if raw_head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if raw_head.startswith(b"GIF8"):
        return "image/gif"
    if raw_head[:4] == b"RIFF" and raw_head[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def image_data_url(image: str) -> str:
    """An Ollama ``images`` entry (raw base64, or already a data URL) as a data URL."""
    image = image.strip()
    if image.startswith("data:"):
        return image
    b64 = "".join(image.split())
    try:
        head = base64.b64decode(b64[:48] + "=" * (-len(b64[:48]) % 4), validate=True)
    except ValueError:
        raise OllamaError(400, "images must be base64-encoded image data") from None
    return f"data:{_sniff_mime(head)};base64,{b64}"


def tool_call_to_openai(call: Any, position: int) -> dict[str, Any]:
    """One Ollama ``tool_calls`` entry (arguments as an object) as an OpenAI one
    (arguments as a JSON string)."""
    fn = call.get("function") if isinstance(call, dict) else None
    name = fn.get("name") if isinstance(fn, dict) else None
    if not isinstance(fn, dict) or not isinstance(name, str) or not name:
        raise OllamaError(400, f"tool_calls[{position}] needs a function with a name")
    args = fn.get("arguments")
    if isinstance(args, str):
        text = args
    else:
        text = json.dumps({} if args is None else args, ensure_ascii=False)
    call_id = call.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = "call_" + uuid.uuid4().hex[:24]
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": text}}


def tool_calls_to_ollama(calls: Any) -> list[dict[str, Any]]:
    """An OpenAI ``tool_calls`` list (a reply's, or a stream delta's) as Ollama's:
    arguments as an object, each call carrying its ``id`` and ``index``. A broken
    call is left out (see :func:`broken_call_in`)."""
    out: list[dict[str, Any]] = []
    for position, call in enumerate(calls if isinstance(calls, list) else []):
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            continue
        args = whole_arguments(fn.get("arguments"))
        if args is None:
            continue
        index = call.get("index")
        out.append({
            "id": call.get("id") or "",
            "function": {
                "index": index if isinstance(index, int) else position,
                "name": fn.get("name") or "",
                "arguments": args,
            }})
    return out


def broken_call_in(calls: Any) -> Optional[str]:
    """What the client is told when an OpenAI ``tool_calls`` list holds a broken call
    (``tool_calling.broken_call_text``), else None."""
    for call in calls if isinstance(calls, list) else []:
        fn = call.get("function") if isinstance(call, dict) else None
        if isinstance(fn, dict) and whole_arguments(fn.get("arguments")) is None:
            return broken_call_text(str(fn.get("name") or ""))
    return None


def message_to_openai(msg: OllamaMessage) -> dict[str, Any]:
    """One Ollama chat message as an OpenAI-shaped message dict."""
    if msg.role not in ("system", "user", "assistant", "tool"):
        raise OllamaError(400, f"unsupported message role {msg.role!r}")
    text = msg.content or ""
    out: dict[str, Any]
    if not msg.images:
        out = {"role": msg.role, "content": text}
    else:
        parts: list[dict[str, Any]] = []
        if text:
            parts.append({"type": "text", "text": text})
        for image in msg.images:
            parts.append({"type": "image_url",
                          "image_url": {"url": image_data_url(image)}})
        out = {"role": msg.role, "content": parts}
    if msg.tool_calls:
        if msg.role != "assistant":
            raise OllamaError(400, "tool_calls belong on an assistant message")
        out["tool_calls"] = [tool_call_to_openai(c, i) for i, c in enumerate(msg.tool_calls)]
    return out


@dataclass
class Plan:
    """A translated request: the OpenAI-shaped *body* plus what the response
    translation needs."""
    body: dict[str, Any]
    stream: bool
    want_thinking: bool = False
    ignored_options: list[str] = field(default_factory=list)
    # True: *body* is a /v1/completions request (``raw: true``), not a chat one.
    raw: bool = False


def _common_fields(req: _Base, resolved_model: str) -> tuple[dict[str, Any], Plan]:
    fields, stop, ignored = options_to_fields(req.options)
    grammar = format_to_grammar(req.format)
    if grammar is not None:
        fields["grammar"] = grammar
    enable_thinking = thinking_requested(req.think)
    if enable_thinking is not None:
        fields["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if stop:
        fields["stop"] = stop
    stream = True if req.stream is None else bool(req.stream)
    body = {"model": resolved_model, "stream": stream, **fields}
    if req.load_model is not None:
        body["load_model"] = req.load_model
    return body, Plan(body=body, stream=stream,
                      want_thinking=bool(enable_thinking),
                      ignored_options=ignored)


def plan_chat(req: OllamaChatRequest, resolved_model: str) -> Plan:
    """Translate an ``/api/chat`` request. The caller handles the load/unload
    idiom (no messages) before calling this."""
    body, plan = _common_fields(req, resolved_model)
    body["messages"] = [message_to_openai(m) for m in (req.messages or [])]
    if req.tools:
        body["tools"] = req.tools
    return plan


def plan_generate(req: OllamaGenerateRequest, resolved_model: str) -> Plan:
    """Translate an ``/api/generate`` request. The caller handles the
    load/unload idiom (no prompt) before calling this.

    With ``raw: true`` the plan is a ``/v1/completions`` request
    (``Plan.raw``): the prompt is sent as given, with no chat template, so
    ``system``, ``template`` and ``think`` have nothing to apply to and are
    listed in ``Plan.ignored_options``; ``images`` is refused with a 400."""
    if req.suffix:
        raise OllamaError(400, "suffix (fill-in-the-middle) is not supported")
    if req.context:
        raise OllamaError(400, "context (a token array from an earlier "
                               "response) is not supported; send the conversation "
                               "with /api/chat")
    if req.raw:
        return _plan_raw_generate(req, resolved_model)
    if req.template:
        raise OllamaError(400, "a request-level template is not supported; the "
                               "model's own chat template is always used")
    body, plan = _common_fields(req, resolved_model)
    messages: list[dict[str, Any]] = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    messages.append(message_to_openai(OllamaMessage(
        role="user", content=req.prompt or "", images=req.images)))
    body["messages"] = messages
    return plan


def _plan_raw_generate(req: OllamaGenerateRequest, resolved_model: str) -> Plan:
    """The ``/v1/completions`` plan for an ``/api/generate`` request with
    ``raw: true``."""
    if req.images:
        raise OllamaError(400, "images cannot be sent with raw: true, which sends "
                               "the prompt as text with no chat template; omit raw "
                               "to send images")
    body, plan = _common_fields(req, resolved_model)
    ignored = []
    if body.pop("chat_template_kwargs", None) is not None:
        ignored.append("think")
    plan.want_thinking = False
    if req.system:
        ignored.append("system")
    if req.template:
        ignored.append("template")
    body["prompt"] = req.prompt or ""
    plan.ignored_options = sorted(plan.ignored_options + ignored)
    plan.raw = True
    return plan


# ------------------------------------------------------------------ #
#  Responses                                                           #
# ------------------------------------------------------------------ #

def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def iso_from_timestamp(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z")


NEVER_EXPIRES = "2318-01-01T00:00:00Z"


def expiry_iso(idle_unload_seconds: int, idle_seconds: Optional[float],
               now: Optional[float] = None) -> str:
    """When a loaded model is due to be unloaded: *idle_unload_seconds* after
    its last request, or ``NEVER_EXPIRES`` when no idle timeout is set."""
    if idle_unload_seconds <= 0:
        return NEVER_EXPIRES
    remaining = max(idle_unload_seconds - max(idle_seconds or 0.0, 0.0), 0.0)
    return iso_from_timestamp((time.time() if now is None else now) + remaining)


def _int_or_none(value: Any) -> Optional[int]:
    return int(value) if _finite_number(value) else None


def usage_stats(usage: Optional[dict[str, Any]], total_ns: int) -> dict[str, int]:
    """Ollama's duration and count fields for a finished reply, from a localm
    ``usage`` block. ``total_duration`` is the wall time of the request;
    ``prompt_eval_duration`` is the time to the first token and
    ``eval_duration`` the decode time implied by the measured tokens per second.
    A field with no measurement behind it is left out."""
    out: dict[str, int] = {"total_duration": max(int(total_ns), 0)}
    if not isinstance(usage, dict):
        return out
    prompt = _int_or_none(usage.get("prompt_tokens"))
    completion = _int_or_none(usage.get("completion_tokens"))
    if prompt is not None:
        out["prompt_eval_count"] = prompt
    if completion is not None:
        out["eval_count"] = completion
    ttft = usage.get("ttft_ms")
    if _finite_number(ttft) and ttft >= 0:
        out["prompt_eval_duration"] = int(ttft * 1_000_000)
    tps = usage.get("tokens_per_sec")
    if completion is not None and _finite_number(tps) and tps > 0:
        out["eval_duration"] = int(completion / tps * 1_000_000_000)
    return out


def done_reason(finish_reason: Optional[str]) -> str:
    return "length" if finish_reason == "length" else "stop"


def _body_fields(kind: str, content: str, thinking: str, done: bool,
                 tool_calls: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    if kind == "chat":
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if thinking:
            message["thinking"] = thinking
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"message": message}
    out: dict[str, Any] = {"response": content}
    if thinking:
        out["thinking"] = thinking
    return out


def reply_object(kind: str, model: str, *, content: str = "", thinking: str = "",
                 done: bool = False, reason: Optional[str] = None,
                 stats: Optional[dict[str, int]] = None,
                 tool_calls: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """One response object (a stream line, or the whole non-streaming reply)."""
    out: dict[str, Any] = {"model": model, "created_at": now_iso()}
    out.update(_body_fields(kind, content, thinking, done, tool_calls))
    out["done"] = done
    if done:
        out["done_reason"] = reason or "stop"
        out.update(stats or {})
    return out


_LINE_BREAKERS = {"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


def encode_line(obj: dict[str, Any]) -> bytes:
    """*obj* as one compact JSON line. The three non-ASCII characters that
    ``str.splitlines`` treats as line breaks are escaped, so a client that
    splits the stream with it still sees one JSON document per line."""
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    for char, escape in _LINE_BREAKERS.items():
        text = text.replace(char, escape)
    return (text + "\n").encode("utf-8")


def completion_to_reply(kind: str, data: dict[str, Any], model: str, *,
                        want_thinking: bool, total_ns: int) -> dict[str, Any]:
    """A non-streaming OpenAI chat completion, or text completion (its choice's
    ``text``), as an Ollama reply.

    Raises a 500 :class:`OllamaError` when the generation failed (the chat path
    reports that as ``finish_reason: "error"`` with the error text as content) or a
    tool call is broken; a call the token limit cut is left out."""
    choices = data.get("choices") or [{}]
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    text = (message.get("content") if "message" in choice
            else choice.get("text")) or ""
    finish = choice.get("finish_reason")
    if finish == "error":
        raise OllamaError(500, text.strip() or "generation failed")
    broken = broken_call_in(message.get("tool_calls"))
    if broken is not None and finish != "length":
        raise OllamaError(500, broken)
    thinking = (message.get("reasoning_content") or "") if want_thinking else ""
    return reply_object(
        kind, model, content=text, thinking=thinking, done=True,
        reason=done_reason(finish),
        stats=usage_stats(data.get("usage"), total_ns),
        tool_calls=tool_calls_to_ollama(message.get("tool_calls")))


# ------------------------------------------------------------------ #
#  Streaming                                                           #
# ------------------------------------------------------------------ #

async def iter_sse_json(chunks: AsyncIterator[Union[str, bytes]]
                        ) -> AsyncIterator[dict[str, Any]]:
    """The JSON objects in an SSE byte or text stream, in order. Comment lines,
    ``[DONE]`` and lines that are not JSON objects are skipped. Closes *chunks*
    when it is closed."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    try:
        async for chunk in chunks:
            pending += chunk if isinstance(chunk, str) else decoder.decode(chunk)
            *lines, pending = pending.split("\n")
            for line in lines:
                obj = _sse_line_json(line)
                if obj is not None:
                    yield obj
        obj = _sse_line_json(pending + decoder.decode(b"", final=True))
        if obj is not None:
            yield obj
    finally:
        close = getattr(chunks, "aclose", None)
        if close is not None:
            await close()


def _sse_line_json(line: str) -> Optional[dict[str, Any]]:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


_ERROR_TEXT_PREFIX = "[inference error"


async def ndjson_stream(events: AsyncIterator[dict[str, Any]], *, kind: str,
                        model: str, want_thinking: bool,
                        started: float) -> AsyncIterator[bytes]:
    """Translate OpenAI chat-completion chunks, or text-completion chunks (their
    choice's ``text``), into Ollama NDJSON lines.

    Status chunks and the role chunk produce nothing. Reasoning deltas become
    ``thinking`` lines when *want_thinking*. A failed generation, and a broken tool
    call the token limit did not cut, end with one ``{"error": ...}`` line. The last
    line carries ``localm_samplers`` when the chunks brought a sampler report
    (``samplers.report_in``)."""
    finish: Optional[str] = None
    usage: Optional[dict[str, Any]] = None
    failure: Optional[str] = None
    held: Optional[str] = None
    broken: Optional[str] = None
    report: Optional[dict[str, Any]] = None
    try:
        async for ev in events:
            report = samplers.report_in(ev) or report
            refusal = ev.get("localm_error")
            if isinstance(refusal, dict):
                failure = str(refusal.get("detail") or "request failed")
                break
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content")
            if reasoning and want_thinking:
                yield encode_line(reply_object(kind, model, thinking=reasoning))
            text = (delta.get("content") if "delta" in choice
                    else choice.get("text"))
            if text:
                if held is not None:
                    yield encode_line(reply_object(kind, model, content=held))
                    held = None
                if text.lstrip().startswith(_ERROR_TEXT_PREFIX):
                    held = text
                else:
                    yield encode_line(reply_object(kind, model, content=text))
            broken = broken_call_in(delta.get("tool_calls")) or broken
            calls = tool_calls_to_ollama(delta.get("tool_calls"))
            if calls:
                if held is not None:
                    yield encode_line(reply_object(kind, model, content=held))
                    held = None
                yield encode_line(reply_object(kind, model, tool_calls=calls))
            reason = choice.get("finish_reason")
            if reason:
                finish = reason
                break
    finally:
        close = getattr(events, "aclose", None)
        if close is not None:
            await close()
    if broken is not None and finish != "length":
        failure = failure or broken
    if failure is not None or finish == "error":
        yield encode_line({"error": failure or (held or "").strip() or "generation failed"})
        return
    if held is not None:
        yield encode_line(reply_object(kind, model, content=held))
    total_ns = int((time.perf_counter() - started) * 1_000_000_000)
    yield encode_line({**reply_object(
        kind, model, done=True, reason=done_reason(finish),
        stats=usage_stats(usage, total_ns)), **samplers.report_field(report)})


# ------------------------------------------------------------------ #
#  Model listings                                                      #
# ------------------------------------------------------------------ #

def model_details(*, fmt: str, family: str = "", parameter_size: str = "",
                  quantization_level: str = "") -> dict[str, Any]:
    return {
        "parent_model": "",
        "format": fmt,
        "family": family,
        "families": [family] if family else None,
        "parameter_size": parameter_size,
        "quantization_level": quantization_level,
    }


_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


def digest_of(entry: dict[str, Any], name: str = "") -> str:
    """A model's digest as 64 lowercase hex characters, never empty: the registry
    entry's recorded SHA-256 (with or without its ``sha256:`` prefix), else the
    SHA-256 of the entry's stable registry ID (or of *name* when it has none),
    which stays the same across renames. Ollama clients shorten the digest to its
    first 12 characters for their ID column."""
    sha = entry.get("sha256")
    if isinstance(sha, str):
        bare = (sha[len("sha256:"):] if sha.startswith("sha256:") else sha).lower()
        if _HEX_DIGEST.fullmatch(bare):
            return bare
    rid = entry.get("id")
    ident = rid if isinstance(rid, str) and rid else name
    return hashlib.sha256(("localm-model:" + ident).encode("utf-8")).hexdigest()


def resolve_model_name(name: str, known: Iterable[str]) -> str:
    """*name* as a registered model name: an exact match, else the name without
    a trailing ``:latest`` (the tag Ollama clients append to a bare name).
    Anything else comes back unchanged for the caller to refuse."""
    names = set(known)
    if name in names:
        return name
    if name.endswith(":latest") and name[:-len(":latest")] in names:
        return name[:-len(":latest")]
    return name
