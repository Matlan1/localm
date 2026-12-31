# SPDX-License-Identifier: AGPL-3.0-or-later
"""RAG plugin: document collections for retrieval-augmented chat.

Routes (mounted by the engine, auto-scoped to the ``rag`` capability):
  GET    /api/rag/collections                  - list collections + stats
  POST   /api/rag/collections                  - create a collection
  GET    /api/rag/collections/{name}           - collection detail + docs
  DELETE /api/rag/collections/{name}           - delete a collection
  POST   /api/rag/collections/{name}/add       - index server files/folders (job)
  POST   /api/rag/collections/{name}/upload    - index uploaded device files (job)
  POST   /api/rag/collections/{name}/query     - retrieve top-k chunks
  POST   /api/rag/collections/{name}/remove-doc - drop one doc
  POST   /api/rag/collections/{name}/repair    - rebuild a damaged index (job)
  POST   /api/rag/collections/{name}/reembed   - recompute vectors with the current model
  GET    /api/rag/rerank                       - whether results are reranked
  GET    /api/rag/embedding                    - embedding-model config + availability
  POST   /api/rag/embedding                    - select the embedding model (job)
  POST   /api/rag/embedding/download           - fetch the configured embedding model
  POST   /api/rag/extract                       - attachment -> text (in memory)

Collections are explicit user data - indexing writes to <data dir>/rag/ in every
session mode, like generated images. /api/rag/extract is the exception: it
converts an uploaded attachment to text entirely in memory, so privacy-mode
chats can use documents without leaving traces.

Background indexing uses the kernel's background-job registry
(``request.app.state.jobs``), created by ``attach_engine``, so a bare ``localm
serve`` has one too and indexing, upload and embedding-model setup all run as
streamed background jobs there exactly as they do under the GUI. The headless
response shape for add/upload is ``{"job_id": ...}`` like the GUI's.

Self-embedding derives its URL from the kernel's own advertised bind coordinates
plus the live engine (``_kernel_self_services``) when the GUI never published
``.self_url`` / ``.active_model``. Query never needs a job; with no embedder
reachable it falls back to lexical-only search (embed_fn=None), the same degrade
path used when embed=False or the embedder itself is unavailable. The background
job stream is served by the kernel's /api/jobs/* endpoints.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import threading
import time
from pathlib import Path

from typing import Literal, Any, Callable, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from localm.cancellation import Cancelled
from localm.debuglog import logger
from localm.executor import get_plugin_executor
from localm.textguard import neutralise

# Which key may use a route: _search_router every key with a right to Knowledge,
# _add_router one that may add (what it may change is checked in the store), _router
# one without a limit.
_router = APIRouter()
_add_router = APIRouter()
_search_router = APIRouter()


def _counted(n: int, noun: str) -> str:
    from localm.rag._store.types import count_noun
    return count_noun(n, noun)


def _loss_hint(e: Exception) -> str:
    """The way out a refused re-index offers, for a job's error line."""
    from localm.rag import EmbeddingLossRefused
    if isinstance(e, EmbeddingLossRefused):
        return (" Start an embedding model and run it again, or send "
                "confirm: true with embed false to re-index without the "
                "embeddings.")
    return ""


def _neutralise_hits(hits: list) -> list:
    """Defang chat control / frame tokens in each retrieved chunk's text before it
    leaves the retrieval boundary (indirect prompt injection).

    A retrieved chunk is UNTRUSTED content: the owner indexed the file, but its
    CONTENT is not trusted - a crafted or malicious document could embed control
    tokens (``<|im_start|>system ...``) or frame markers to forge a role or inject
    instructions when the chunk is spliced into the chat prompt. Neutralising here
    means EVERY consumer (the GUI's chat injection, the KB search view, any future
    tool) gets defanged content by construction. Non-text fields (source / pos /
    score) are metadata and left untouched."""
    for h in hits:
        if isinstance(h, dict) and isinstance(h.get("text"), str):
            h["text"] = neutralise(h["text"])
    return hits


class RagCreateRequest(BaseModel):
    name: str


class RagAddRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    # Files that look like keys, passwords or certificates, in the folders and
    # archives of ``paths``: false leaves them out, true adds them. Owner only.
    key_files: bool = False
    embed: bool = True            # try embeddings; degrades to lexical-only
    reindex: bool = False         # force re-index even unchanged files (repair)
    # A re-index that would remove the embeddings the collection has (no
    # embedder, or embed false) is a 409 until this is true.
    confirm: bool = False


class RagQueryRequest(BaseModel):
    query: str
    k: int = Field(4, ge=1)
    # Drop hits below the collection's absolute relevance floor
    # (Collection.query relevant_only).
    relevant_only: bool = False
    # None follows the rag_rerank setting; True or False overrides it for this
    # query.
    rerank: Optional[bool] = None
    # The user's previous message. With relevant_only, a query that refers back to
    # the conversation is searched together with it (Collection.query context).
    context: Optional[str] = None


class RagAccessRequest(BaseModel):
    who: Literal["all", "owner", "keys"]
    keys: dict[str, Literal["read", "write"]] = Field(default_factory=dict)
    before: Optional[dict] = None

    @field_validator("keys", mode="before")
    @classmethod
    def _an_empty_list_is_none(cls, keys):
        return keys or {}


class RagRemoveDocRequest(BaseModel):
    path: str


class RagRemoveGoneRequest(BaseModel):
    docs: list[str] = Field(default_factory=list)
    folders: list[str] = Field(default_factory=list)


class RagExtractRequest(BaseModel):
    filename: str
    content_b64: str              # in-memory extraction - no disk writes
    # None = the whole file. A number requests an excerpt of that many characters.
    max_chars: int | None = None


class RagUploadItem(BaseModel):
    filename: str
    content_b64: str


class RagUploadRequest(BaseModel):
    files: list[RagUploadItem]
    embed: bool = True            # try embeddings; degrades to lexical-only
    reindex: bool = False         # force re-index of an unchanged upload
    confirm: bool = False         # as RagAddRequest.confirm
    # Also add the files inside an uploaded archive that look like keys, passwords
    # or certificates. Owner only: any other key's upload goes in whole.
    key_files: bool = False
    # What to do with a file whose name a document with another text has: "replace" that
    # text, or "keep" both. None: ask (409).
    same_name: Literal["replace", "keep"] | None = None
    # The ``seen`` of that 409: "replace" is asked again when these documents changed since.
    seen: str | None = None
    # The uploaded document (as the details name it) the one file is meant for, whatever its name.
    # Owner only. A file another document was made from is refused (409, "other_document").
    into: str | None = None


class EmbeddingModelRequest(BaseModel):
    model: str                    # an internal key, a registered model name, or a GGUF path
    # False: report what switching might invalidate, without writing config or
    # resetting the embedder. True: perform the switch.
    confirm: bool = False


class RagRepairRequest(BaseModel):
    # Recompute embeddings while repairing. If no embedder is available, or this
    # is False, and the collection currently has vectors, repairing drops it to
    # lexical-only; that case requires `confirm`.
    embed: bool = True
    confirm: bool = False


def _make_self_embed(self_url: str, active_model):
    """Embed via this server's own /v1/embeddings - the endpoint holds the
    inference semaphore, so indexing never races a chat reply. Raises when the
    backend has no embedding support (GGUF ctypes binding); callers degrade to
    lexical-only. Raises EmbedTextRefused when the model's pre-tokenizer refuses
    one of the texts.

    Sends the EMBEDDING model's registered name (from the ``embedding_model``
    config key), not the chat model name. /v1/embeddings recognises a registry
    entry with model_type="embedding" and routes it directly to embed_texts()
    without trying to load a chat engine - so embedding works even when no chat
    model is loaded.

    Returns ``EmbeddedVectors`` labelled with the model the endpoint names in
    its reply, the model that produced the vectors."""
    def _self_embed(texts: list) -> list:
        from localm.selfclient import self_request
        from localm.audit import request_privacy_headers
        from localm.config import load_config as _lc
        from localm.inference.embedder import DEFAULT_EMBEDDING_MODEL
        _cfg = _lc()
        emb_name = str(_cfg.get("embedding_model") or DEFAULT_EMBEDDING_MODEL).strip()
        r = self_request("POST", "/embeddings",
                         json={"input": texts, "model": emb_name or "localm"},
                         timeout=600, base_url=self_url,
                         headers=request_privacy_headers())
        if not r.ok:
            # Surface the endpoint's actionable detail instead of the bare HTTP status.
            detail = ""
            try:
                detail = (r.json() or {}).get("detail") or ""
            except Exception:
                detail = (r.text or "").strip()
            from localm.inference.pretokenizer_guard import parse_refusal
            if parse_refusal(str(detail)) is not None:
                from localm.rag.store import EmbedTextRefused
                raise EmbedTextRefused(str(detail))
            raise RuntimeError(detail or f"embeddings endpoint returned HTTP {r.status_code}")
        from localm.jsonreply import response_json
        from localm.inference.embedder import EmbeddedVectors
        body = response_json(r)
        return EmbeddedVectors([d["embedding"] for d in body["data"]],
                               model=body.get("model") or None)
    return _self_embed


def _make_self_classify(self_url: str, active_model):
    """A gated LLM tie-break for a document's format label, via this server's own
    /v1/chat/completions. Used ONLY when the free structural heuristic is unsure
    (see rag.extract.classify_format).

    Short-circuits to None when NO chat model is loaded (``active_model()`` is
    falsy): indexing is frequently embedding-only, and firing a chat request with
    no model would just burn the 10s request timeout per unknown extension for
    nothing. The caller then falls back to the plain "text" label - no stall. The
    returned function's ``ready()`` says whether a chat model is loaded now."""
    def _self_classify(text_snippet: str) -> Optional[str]:
        model = active_model()
        if not model:
            return None
        from localm.selfclient import self_request
        from localm.audit import request_privacy_headers
        prompt = (
            "You are a file format classifier. Respond ONLY with a single lowercase word "
            "identifying the format of the code/configuration/text snippet below "
            "(e.g., json, yaml, csv, python, javascript, html, markdown, ini, xml, or text). "
            "Do not include any extra words, formatting, markdown formatting, or punctuation.\n\n"
            f"Snippet:\n{text_snippet[:1000]}"
        )
        try:
            r = self_request("POST", "/chat/completions",
                             json={
                                 "model": model,
                                 "messages": [{"role": "user", "content": prompt}],
                                 "temperature": 0.0,
                                 "max_tokens": 10,
                             },
                             timeout=10, base_url=self_url,
                             headers=request_privacy_headers())
            if r.ok:
                body = r.json()["choices"][0]
                if body.get("finish_reason") == "error":
                    # The backend caught a generation crash and rendered it as a
                    # normal 200 (http_server._complete's design, for the chat
                    # UI) - the content is an internal error message, not a real
                    # classification. Fall back to the heuristic label instead of
                    # trusting it.
                    from localm.debuglog import logger
                    logger.debug("rag classify: tie-break backend errored mid-"
                                 "generation, falling back to heuristic label: %s",
                                 body["message"]["content"].strip())
                    return None
                choice = body["message"]["content"].strip().lower()
                choice = choice.replace("`", "").replace(".", "")
                return choice
            # Non-ok HTTP response: self_request does not raise on a non-2xx, so log
            # the tie-break failure before falling back to the heuristic label.
            from localm.debuglog import logger
            logger.debug("rag classify: tie-break returned HTTP %s, falling back "
                         "to heuristic label", getattr(r, "status_code", "?"))
        except Exception as e:
            # Best-effort tie-break: log the failure, the caller falls back to the
            # "text" label.
            from localm.debuglog import logger
            logger.debug("rag classify: self-classification tie-break failed, "
                         "falling back to heuristic label: %s", e)
        return None
    _self_classify.ready = lambda: bool(active_model())  # pyright: ignore[reportFunctionMemberAccess]
    return _self_classify


# Seconds an image description may take end to end, including any wait for a
# vision model to load. See test_the_waits_leave_an_image_description_a_minute_for_load_and_reply.
_DESCRIBE_TIMEOUT_S = 180
_DESCRIBE_MAX_TOKENS = 1000
_DESCRIBE_CONTINUATIONS = 4
_CONTINUE_PROMPT = ("Your answer stopped early. Continue it: begin by writing the last "
                    "word of your answer so far again, in full, then go on without "
                    "repeating anything else.")

# Longest previous-message context a Knowledge query uses, in characters.
_QUERY_CONTEXT_CHARS = 600


def _image_refusal_message(model: Optional[str], response, detail: str) -> str:
    """Why an image could not be described, from what the server reported: the
    installed vision models, and for each one tried the error its load gave.

    *model* is the loaded chat model that was preferred, *response* the 400 and
    *detail* its body text."""
    from localm.model_manager import vision_capable_models
    head = f"{model or 'The loaded model'} cannot read images"
    installed = vision_capable_models()
    if not installed:
        return (f"{head} and no installed model is known to read images "
                "(pull a vision model, or give a model its projector, to index images).")
    routing: dict = {}
    try:
        routing = json.loads(response.headers.get("X-Localm-Model-Routing") or "{}")
    except Exception:
        # A header that does not parse adds no detail; the refusal still carries
        # the server's own text.
        pass
    problems = [str(e) for e in routing.get("load_errors") or []]
    problems += [f"{s.get('model')} was skipped because its last load failed ({s.get('reason')})"
                 for s in routing.get("skipped") or [] if isinstance(s, dict)]
    if routing.get("suggested") and routing.get("ask_reason"):
        problems.append(f"{routing['suggested']} was not loaded: {routing['ask_reason']}")
    names = ", ".join(installed)
    if problems:
        return (f"{head}, and the installed vision models ({names}) could not be "
                f"used: {'; '.join(problems)}")
    reason = detail.split(" Switch to it", 1)[0]
    return (f"{head}, and the installed vision models ({names}) were not used: "
            f"{reason}")


def _routing_note(response) -> Optional[tuple[str, str]]:
    """``(model, line)`` naming the model that described an image when routing
    answered with a model other than the loaded one, from *response*'s
    ``X-Localm-Model-Routing`` header; the line adds what using it cost when the
    request accepted that in advance. None when the loaded model answered or the
    header is absent or unreadable."""
    try:
        routing = json.loads(response.headers.get("X-Localm-Model-Routing") or "{}")
    except (TypeError, ValueError, AttributeError, RecursionError):
        return None
    if not isinstance(routing, dict) or not routing.get("routed"):
        return None
    model = str(routing.get("resolved") or "")
    if not model:
        return None
    line = f"images are described by {model}"
    if routing.get("accepted") and routing.get("ask_reason"):
        line += f" ({routing['ask_reason']})"
    return model, line


_IN_USE_RETRY_DEFAULT_S = 15.0
_IN_USE_RETRY_MAX_S = 300.0


def _wait_retry_after(response, on_wait: Optional[Callable[[str], None]]) -> None:
    """Sleep for *response*'s ``Retry-After`` seconds (15 when absent or not a
    number, at most 300), calling ``on_wait("")`` about once a second."""
    try:
        delay = float(response.headers.get("Retry-After") or _IN_USE_RETRY_DEFAULT_S)
    except (TypeError, ValueError):
        delay = _IN_USE_RETRY_DEFAULT_S
    deadline = time.monotonic() + min(max(delay, 1.0), _IN_USE_RETRY_MAX_S)
    while True:
        if on_wait is not None:
            on_wait("")
        left = deadline - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(1.0, left))


_IMAGE_WAIT = ("describing images loads a vision model", "images are described",
               "describing images")
_AUDIO_WAIT = ("transcribing audio loads an audio model", "audio is transcribed",
               "transcribing audio")


def _send_while_in_use(send, on_wait: Optional[Callable[[str], None]], wording):
    """``send()`` (a self request), repeated after each ``Retry-After`` while
    it answers 503 with ``X-Localm-Model-In-Use``; returns the first other
    response. *wording* is ``(what loads, what then happens, the task)``:
    ``on_wait`` gets one line naming the model in use when the first wait
    starts, "" about once a second while waiting (``_wait_retry_after``), and
    one line when the wait is over."""
    loads, outcome, task = wording
    waited_for = ""
    while True:
        r = send()
        in_use = (r.headers.get("X-Localm-Model-In-Use") or ""
                  if r.status_code == 503 else "")
        if not in_use:
            break
        if not waited_for and on_wait is not None:
            on_wait(f"waiting: {loads}, which unloads {in_use}; it is in use, so "
                    f"{outcome} once it is idle")
        waited_for = in_use
        _wait_retry_after(r, on_wait)
    if waited_for and on_wait is not None:
        on_wait(f"{waited_for} is idle; {task} goes on")
    return r


_TRANSCRIBE_TIMEOUT_S = 1800


def _make_self_transcribe_audio(self_url: str):
    """Transcribe audio through this server's own ``/v1/audio/transcriptions``
    (Whisper, or an installed model that hears audio), sent with
    ``spare_models_in_use`` so a model in use is not unloaded for it.

    The returned ``transcribe(data, filename, on_wait=None)`` gives the
    transcript text. It raises ``NoTextToIndex`` with
    ``AUDIO_NO_SPEECH_MODEL_REASON`` when the server has no speech model (501),
    with ``AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON`` when the network mode
    keeps its speech model from being downloaded (409), and ``RuntimeError``
    with the server's message for any other error. While
    the server answers that a model is in use it waits (``_send_while_in_use``,
    *on_wait*)."""
    def _transcribe(data: bytes, filename: str,
                    on_wait: Optional[Callable[[str], None]] = None) -> str:
        from localm.audit import request_privacy_headers
        from localm.jsonreply import response_json
        from localm.rag.extract import (AUDIO_NO_SPEECH_MODEL_REASON,
                                        AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON,
                                        NoTextToIndex)
        from localm.selfclient import self_request
        r = _send_while_in_use(
            lambda: self_request(
                "POST", "/audio/transcriptions",
                files={"file": (Path(filename).name, data)},
                data={"response_format": "json", "spare_models_in_use": "true"},
                timeout=_TRANSCRIBE_TIMEOUT_S, base_url=self_url,
                headers=request_privacy_headers()),
            on_wait, _AUDIO_WAIT)
        if r.ok:
            answer = response_json(r)
            if not isinstance(answer, dict):
                raise RuntimeError("the transcription route answered with "
                                   f"{type(answer).__name__}, not a JSON object")
            return str(answer.get("text") or "")
        try:
            body = r.json()
        except (ValueError, RecursionError):
            body = None
        detail = str(body.get("detail") or "") if isinstance(body, dict) else r.text[:500]
        if r.status_code == 409:
            raise NoTextToIndex(f"{filename} was not transcribed: {detail}",
                                AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON)
        if r.status_code == 501:
            raise NoTextToIndex(f"{filename} was not transcribed: {detail}",
                                AUDIO_NO_SPEECH_MODEL_REASON)
        raise RuntimeError(detail or f"HTTP {r.status_code}")
    return _transcribe


def _describer_with_notes(describe, say):
    """*describe* (a ``_make_self_describe_image`` function) as a plain
    ``DescribeImageFn`` that calls ``say(line)`` the first time each other model
    describes an image (``_routing_note``) and passes *say* as its ``on_wait``."""
    if describe is None:
        return None
    seen: set = set()

    def _note(model: str, line: str) -> None:
        if model not in seen:
            seen.add(model)
            say(line)

    def _describe(image_bytes: bytes, mime_type: str) -> Optional[str]:
        return describe(image_bytes, mime_type, on_note=_note, on_wait=say)
    return _describe


def _joined(parts: list) -> str:
    """The pieces of one answer given over several requests, as one text. A
    piece whose first word starts with the last word of the text before it
    (``_CONTINUE_PROMPT`` asks for that word again, also when it was cut in the
    middle) replaces that word; otherwise a space goes between two pieces that
    would run two words together."""
    out = ""
    for piece in parts:
        if out and piece:
            tail = re.search(r"(?<!\S)\S+$", out)
            head = re.match(r"\s*(\S+)", piece)
            if tail and head and head.group(1).startswith(tail.group(0)):
                out = out[:tail.start()] + piece.lstrip()
                continue
            if not out[-1].isspace() and not piece[0].isspace():
                out += " "
        out += piece
    return out.strip()


def _make_self_describe_image(self_url: str, active_model):
    """Describe image via this server's own /chat/completions (vision support).

    The active model is only preferred: when it cannot read images the server
    answers with an installed model that can, whatever the chat model autoswitch
    setting is, and without asking when loading that model unloads the chat
    model (``route_without_asking``); the chat model stays the one an unnamed
    request resolves to. ``on_note(model, line)``, when given, is called with
    ``_routing_note``'s answer when another model described the image.

    While the server answers 503 with ``X-Localm-Model-In-Use`` (loading the
    vision model would unload a model that is in use), the request is repeated
    after each ``Retry-After``; ``on_wait(line)``, when given, is called once
    with a line naming that model, then with "" about once a second while
    waiting (an exception it raises ends the wait), and once more with a line
    when the wait is over.

    An answer the model's output limit stopped (``finish_reason`` "length") is
    continued with up to ``_DESCRIBE_CONTINUATIONS`` follow-up requests; one
    still cut short, or whose follow-up request failed, is returned as a
    ``PartialDescription``."""
    def _self_describe_image(image_bytes: bytes, mime_type: str,
                             on_note: Optional[Callable[[str, str], None]] = None,
                             on_wait: Optional[Callable[[str], None]] = None
                             ) -> Optional[str]:
        from localm.selfclient import self_request
        from localm.audit import request_privacy_headers
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64}"
        from localm.jsonreply import response_json
        from localm.rag.extract import PartialDescription
        prompt = "Describe this image in detail. Extract any visible text, handwriting, diagram structure, or code verbatim."
        question = {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
        body = {
            "model": active_model() or "localm",
            "pin_model": False,
            "model_autoswitch": "image",
            "route_without_asking": True,
            "messages": [question],
            "temperature": 0.2,
            "max_tokens": _DESCRIBE_MAX_TOKENS,
        }
        parts: list[str] = []
        for _ in range(_DESCRIBE_CONTINUATIONS + 1):
            if parts:
                body["messages"] = [question,
                                    {"role": "assistant", "content": _joined(parts)},
                                    {"role": "user", "content": _CONTINUE_PROMPT}]
            r = _send_while_in_use(
                lambda: self_request("POST", "/chat/completions", json=body,
                                     timeout=_DESCRIBE_TIMEOUT_S, base_url=self_url,
                                     headers=request_privacy_headers()),
                on_wait, _IMAGE_WAIT)
            if not r.ok:
                if parts:
                    logger.info("rag: continuing a cut-short image description failed "
                                "(HTTP %s); it is indexed as cut short", r.status_code)
                    return PartialDescription(_joined(parts))
                break
            choice = response_json(r)["choices"][0]
            if not parts and on_note is not None:
                note = _routing_note(r)
                if note is not None:
                    on_note(*note)
            if choice.get("finish_reason") == "error":
                if parts:
                    logger.info("rag: continuing a cut-short image description failed; "
                                "it is indexed as cut short")
                    return PartialDescription(_joined(parts))
                # The backend caught a generation crash (e.g. the vision worker
                # died on undecodable image bytes) and rendered it as a normal
                # 200 (http_server._complete's design, for the chat UI) - the
                # content is an internal error message, never a real
                # description. Raise so extract_bytes records a clean per-file
                # failure instead of indexing the crash text as content.
                raise RuntimeError(choice["message"]["content"].strip())
            parts.append(choice["message"]["content"] or "")
            if choice.get("finish_reason") != "length":
                # "" means the model answered with an empty description.
                return _joined(parts)
        else:
            return PartialDescription(_joined(parts))
        # Not OK: surface the endpoint's real error. A transport error from
        # self_request propagates rather than being swallowed to None.
        err_detail = ""
        try:
            err_detail = r.json().get("detail") or ""
        except Exception:
            # Best-effort extraction of the endpoint's error detail; the raise below
            # always surfaces the failure, falling back to the HTTP status.
            pass
        if ("cannot accept image input" in err_detail
                or "UnsupportedInputError" in err_detail
                or "vision" in err_detail):
            raise RuntimeError(_image_refusal_message(active_model(), r, err_detail))
        raise RuntimeError(err_detail or f"HTTP {r.status_code}")
    return _self_describe_image


def _get_collection(name: str, sender: Optional[str] = None):
    """The loaded collection *name*; 404 when it is not there, or not for the key *sender*,
    which is asked before anything is loaded."""
    from localm.rag import Collection
    if not Collection.is_there_for(name, sender):
        raise HTTPException(404, f"No such collection: {name}")
    try:
        coll = Collection(name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not coll.exists():
        raise HTTPException(404, f"No such collection: {name}")
    return coll


def _get_collection_unloaded(name: str):
    """``_get_collection`` without reading the collection's files: only the 400
    and 404 checks. For a write whose ``Collection`` method loads the
    collection itself under its lock (``add_paths``, ``add_uploads``)."""
    from localm.rag import Collection
    try:
        coll = Collection(name, load=False)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not coll.exists():
        raise HTTPException(404, f"No such collection: {name}")
    return coll


async def _get_collection_off_loop(name: str, request: Request):
    """``_get_collection`` on the plugin pool: on a snapshot-cache miss it parses
    chunks.jsonl and vectors.json, which must not run on the event loop."""
    return await asyncio.get_running_loop().run_in_executor(
        get_plugin_executor(), _get_collection, name, _caller(request)["sender"])


def _caller(request: Request) -> dict:
    """Who asks, as the store takes it: ``sender``, the key (``principal_id``), None for the
    owner, and ``limited``, whether it may change only what it added."""
    from localm import scopes
    import localm.inference.http_server as _hs
    if _hs.caller_is_operator(request):
        return {"sender": None, "limited": False}
    return {"sender": _hs.principal_id(request),
            "limited": not _hs.caller_grants(request, scopes.RAG)}


async def _require_shown(name: str, request: Request, coll=None) -> None:
    """Raise 404 when the caller is not shown collection *name* (``Collection.is_there_for``).
    *coll*, the collection this request writes to, is told the key (``Collection.for_key``)."""
    from localm.rag import Collection
    sender = _caller(request)["sender"]
    if coll is not None:
        coll.for_key = sender
    if not await asyncio.get_running_loop().run_in_executor(
            get_plugin_executor(), Collection.is_there_for, name, sender):
        raise HTTPException(404, f"No such collection: {name}")


def _may_write(name: str, request: Request) -> bool:
    """Whether the caller may change collection *name*, as far as its own right goes; True for
    a name no collection can have."""
    from localm import scopes
    import localm.inference.http_server as _hs
    from localm.rag.store import _own_name, may_write
    try:
        own = _own_name(name)
    except ValueError:
        return True
    return (_hs.caller_grants(request, scopes.RAG_ADD)
            and may_write(own, _caller(request)["sender"]))


async def _require_write(name: str, request: Request, coll=None) -> None:
    """``_require_shown``, and 403 when the caller may only read collection *name*."""
    from localm.rag import OnlyReads
    await _require_shown(name, request, coll)
    if not _may_write(name, request):
        raise HTTPException(403, str(OnlyReads()))


def _dim_mismatch(stats: dict, active_dim) -> bool | None:
    """Best-effort: does *stats* (a ``stats()``-shaped dict) disagree with
    *active_dim* (the currently RESIDENT embedder's dimension, from
    ``embedder.loaded_dim()`` - or None when nothing is loaded)?

    None whenever an honest comparison cannot be made - no vectors to compare,
    this collection's own dimension is unknown, or no embedder happens to be
    loaded right now - never folded into a false "matches". Mirrors
    ``_collection_dim_report``'s own three-way split, answered from whatever is
    already resident instead of loading the target model, which is what makes
    this cheap enough to run on every listing or detail request."""
    dim = stats.get("vector_dim")
    if not stats.get("has_vectors") or dim is None or active_dim is None:
        return None
    return dim != active_dim


def _collection_dim_report(target_dim: int) -> dict:
    """Compare every existing collection's currently stored vector dimension
    against *target_dim* (a newly selected embedding model's own dimension), so
    switching models can name exactly what it is about to invalidate instead of a
    generic "click reindex" pointer that says which collections need it for no
    one.

    ``/api/rag/collections`` reports ``has_vectors`` as a purely OFFLINE fact (are
    >=80% of this collection's chunks embedded), never compared against the model
    actually active right now, so a collection built under a now-replaced model
    still shows "hybrid" with no badge and only an actual query discovers the
    dimension mismatch and quietly drops to BM25 (see Collection._vector_scores'
    own guard, which this mirrors by reading the same ``vector_dim()``).

    Three buckets; a collection with no vectors at all lands in none of them -
    there is nothing for a model switch to invalidate:
      "degrades": has vectors at a KNOWN dimension that no longer matches
                  target_dim - falls back to BM25/lexical the moment it is next
                  queried, unless re-embedded first.
      "unknown":  has vectors, but the stored dimension cannot be established (a
                  legacy index, or one _load() already found unusable) - NEVER
                  folded into "fine" or "degrades", since neither is known.
    Collections whose dimension already matches are only counted
    (``unaffected``), not named.

    Best-effort per collection: one that fails to even construct (a stale
    directory mid-delete, an OS error) is counted into "unknown" rather than
    aborting the model switch this report is secondary to."""
    from localm.rag import Collection, collection_names
    degrades: list = []
    unknown: list = []
    unaffected = 0
    for name in collection_names():
        try:
            coll = Collection(name, cache=False)
            stats = coll.stats()
            if not stats["has_vectors"]:
                continue
            dim = coll.vector_dim()
        except Exception as e:
            unknown.append({"name": name,
                             "reason": f"could not be read ({type(e).__name__}: {e})"})
            continue
        if dim is None:
            # Not reached under the current has_vectors/vector_dim coupling; degrades
            # to "unknown" rather than to "fine".
            unknown.append({"name": name,
                             "reason": stats.get("vector_degrade_reason")
                                       or "dimension unknown"})
        elif dim != target_dim:
            degrades.append({"name": name, "dim": dim, "n_chunks": stats["n_chunks"]})
        else:
            unaffected += 1
    return {"degrades": degrades, "unknown": unknown, "unaffected": unaffected}


def _require_jobs(request: Request):
    """The background job manager.

    Present on any app built through ``attach_engine``, which creates it -
    including a bare ``localm serve``.

    The guard stays because it catches a CONSTRUCTION error (a router mounted on
    an app that never ran attach_engine), where a clean 503 beats an unguarded
    AttributeError turning into an opaque 500."""
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(503, "This server has no background job registry, "
                                 "so indexing cannot be started.")
    return jobs


def _kernel_self_services(request: Request):
    """Derive ``(self_url, active_model)`` from the KERNEL's own state when the GUI
    shell never published them. ``attach_gui`` is the only setter of
    ``app.state.self_url`` / ``.active_model``, so a bare ``localm serve``
    (api-mode) would otherwise have no way to self-embed and every headless index
    would silently degrade to lexical-only. But ``localm serve`` still advertises
    its bind coordinates (``instance_scheme`` / ``instance_port``, set by
    ``instances.advertise`` before uvicorn accepts a request), and the live engine
    is ``http_server._engine`` - the same two sources ``mount_gui_surface`` uses to
    build these very callables. Returns ``(None, None)`` when the coordinates are
    absent (a bare ``create_app`` test, or before ``advertise``), so the caller
    degrades cleanly to lexical-only rather than dialling a bogus URL."""
    port = getattr(request.app.state, "instance_port", None)
    if not port:
        return None, None
    scheme = getattr(request.app.state, "instance_scheme", None) or "http"
    from localm.bindhost import self_connect_host, url_host
    _h = url_host(self_connect_host(getattr(request.app.state, "bind_host", None)))
    self_url = f"{scheme}://{_h}:{port}/v1"

    def _active() -> str:
        import localm.inference.http_server as _hs
        eng = getattr(_hs, "_engine", None)
        return eng.display_name if eng is not None else ""

    return self_url, _active


def _self_coordinates(request: Request):
    """``(self_url, active_model)`` for this server's own API: what the GUI
    shell published via ``attach_gui``, else the kernel's advertised
    coordinates (``_kernel_self_services``); either may be None."""
    self_url = getattr(request.app.state, "self_url", None)
    active_model = getattr(request.app.state, "active_model", None)
    if not self_url or active_model is None:
        derived_url, derived_active = _kernel_self_services(request)
        self_url = self_url or derived_url
        if active_model is None:
            active_model = derived_active
    return self_url, active_model


def _self_transcriber(request: Request):
    """``_make_self_transcribe_audio`` over this server's own URL, or None when
    that URL is not known."""
    self_url, _ = _self_coordinates(request)
    return _make_self_transcribe_audio(self_url) if self_url else None


def _transcriber_reporting(transcribe, say):
    """*transcribe* (a ``_make_self_transcribe_audio`` function, or None) as a
    plain ``TranscribeAudioFn`` that reports waits through *say*; None when
    *transcribe* is None."""
    if transcribe is None:
        return None

    def _transcribe(data: bytes, filename: str) -> str:
        return transcribe(data, filename, on_wait=say)
    return _transcribe


def _self_services(request: Request):
    """Best-effort self_embed/self_classify/self_describe helpers built from this
    server's own /v1/* endpoints, or a matching trio of ``None`` when neither the
    GUI shell nor the kernel's bind coordinates are available. The GUI shell
    publishes ``self_url`` / ``active_model`` via ``attach_gui``; a bare ``localm
    serve`` (api-mode) does not, so they are derived from the kernel's own
    advertised coordinates instead (see ``_kernel_self_services``) rather than
    degrading every headless index to lexical-only. ``embed_fn=None`` etc. are
    already-supported degrade paths in the store layer (lexical-only search, no
    format tie-break, no image description) - the same fallback used when
    embed=False or the embedder itself is unavailable, so this never crashes the
    request.

    ``self_embed`` is additionally withheld (None) whenever no embedding model
    currently resolves to a file (``resolve_embedding_model_path``, the same
    check ``GET /api/rag/embedding`` reports as ``installed``), regardless of
    whether the GUI shell or kernel coordinates are present. ``self_classify``
    and ``self_describe`` are unaffected: both key off ``active_model``, the
    chat model, not the embedder."""
    self_url, active_model = _self_coordinates(request)
    if not self_url or active_model is None:
        return None, None, None
    from localm.inference.embedder import resolve_embedding_model_path
    self_embed = (_make_self_embed(self_url, active_model)
                  if resolve_embedding_model_path(allow_download=False) else None)
    return (self_embed,
            _make_self_classify(self_url, active_model),
            _make_self_describe_image(self_url, active_model))


# The two embedding-degrade lines rag/_store/indexing.py emits (add_paths/add_uploads).
_DEGRADE_UNAVAILABLE = "embeddings unavailable"
_DEGRADE_NON_FINITE = "embeddings had non-finite"


def _log_progress(text: str) -> None:
    """Route an indexing progress line to the logger.

    The two embedding-degrade lines ("embeddings unavailable ..." and
    "embeddings had non-finite ...") are logged at WARNING under the
    ``rag index degrade:`` prefix, so they reach the always-on activity ring
    and a bug report; the non-finite form is logged without the document's
    name. Every other line names a document or path, so it is logged at
    DEBUG only: verbatim as debug-log content (``debuglog.log_content``, which
    a bug report leaves out) when the debug log may hold content, otherwise as
    a fixed line with the identity withheld. DEBUG never enters the activity ring.

    Paired with the job stream push rather than replaced by it - see
    ``_job_progress``."""
    if text.startswith(_DEGRADE_UNAVAILABLE):
        logger.warning("rag index degrade: %s", text)
        return
    if text.startswith(_DEGRADE_NON_FINITE):
        logger.warning("rag index degrade: embeddings had non-finite (NaN/inf) "
                       "values for a document - indexing it lexical-only")
        return
    from localm.debuglog import log_content
    if not log_content("rag index: %s", text):
        logger.debug("rag index progress (document identity withheld)")


def _tell_a_key(job, said) -> None:
    """Send every text line of *job*, the job manager's own too, through *said*
    (``told_for``): *job* belongs to a key other than the owner's."""
    push = job.push

    def push_told(event: dict) -> None:
        if isinstance(event.get("text"), str):
            event = {**event, "text": said(event["text"])}
        push(event)

    job.push = push_told


def _job_progress(job, coll):
    """``on_progress`` for an indexing job: each non-empty line goes to the job's
    event stream AND to the log, and any call that also carries done/total
    (reembed's batch loop, the per-file indexing loops) additionally reports it
    through ``Job.progress``. An empty line is neither pushed nor logged.

    Both, not either. The stream is what a watching client sees live, with the
    document names, but it is ephemeral, per-job and bounded; the log carries
    the embedding-degrade warnings a bug report needs (see ``_log_progress``).

    The structured branch reuses the SAME ``done``/``total``/``unit`` the text was
    already formatted from - rag/_store/indexing.py builds both from one set of
    numbers in a single call - rather than a second, independent computation here
    that could drift from the line a viewer reads.

    Raises ``jobmanager.JobCancelled`` once the job was cancelled, or the key it was
    started with may not write to the collection *coll* any more, which ends the
    run: an index being written is finished first, otherwise nothing of the run is
    saved."""
    from localm.rag.store import may_write

    def _cb(text: str, *, phase=None, done=None, total=None, unit=None) -> None:
        if not may_write(coll.name, coll.for_key):
            job.cancel()
        job.raise_if_cancelled()
        if text:
            job.push({"type": "line", "text": text})
            _log_progress(text)
        if done is not None or total is not None:
            job.progress(phase=phase, done=done, total=total, unit=unit)
    return _cb


def _push_not_indexed(job, not_indexed: list) -> None:
    """Push the files skipped for holding no text, counted by reason; nothing
    when *not_indexed* is empty."""
    from localm.rag.store import not_indexed_summary
    if not not_indexed:
        return
    job.push({"type": "line",
              "text": f"  skipped, nothing to index ({len(not_indexed)}):"})
    for line in not_indexed_summary(not_indexed):
        job.push({"type": "line", "text": f"    {line}"})


_KEY_FILES_OWNER_ONLY = ("Files that look like keys, passwords or certificates "
                         "are never added with this key.")


def _push_index_summary(job, result: dict, owner: bool = True, name_of: Callable = str) -> None:
    """Push the closing lines of an add or upload job: the counts, then the
    files skipped for holding no text (by reason), the number of key files left
    out, that removed documents stay out, then up to ten failures. When the job is not
    the *owner*'s, without the number of these documents and of all chunks."""
    from localm.rag.store import removed_sentence
    not_indexed = (result.get("not_indexed") or []) + (result.get("refused") or [])
    job.push({"type": "line", "text": (
        f"done: {result['added']} added, "
        f"{result['updated']} updated, "
        f"{result['skipped']} unchanged, "
        f"{len(not_indexed)} skipped, "
        f"{len(result['failed'])} failed"
        + (f" - {_counted(result['chunks'], 'chunk')} total" if owner else ""))})
    _push_not_indexed(job, [{**i, "path": name_of(i["path"])} for i in not_indexed])
    _push_left_out_keys(job, result)
    if result.get("localm_files_left"):
        job.push({"type": "line", "text": "  LocaLM's own files were left out."})
    for f in result.get("saved_as") or []:
        job.push({"type": "saved_as", **f})
    if n := len(result.get("stay_out") or []):
        job.push({"type": "line", "text": "  " + (
            f"{removed_sentence(n)} (Info on the Knowledge page lists {'it' if n == 1 else 'them'})"
            if owner else "Files removed from this collection earlier stay out.")})
    for f in result["failed"][:10]:
        job.push({"type": "line",
                  "text": f"  failed: {name_of(f['path'])}: {f['error']}"})
    if len(result["failed"]) > 10:
        job.push({"type": "line",
                  "text": f"  ... and {len(result['failed']) - 10} more failed"})
    truncated = result.get("truncated") or []
    if truncated:
        job.push({"type": "line", "text": (
            f"  cut short ({len(truncated)}): indexed with part of a description "
            "missing, the vision model's output limit was reached:")})
        for t in truncated[:10]:
            parts = t.get("parts") or []
            more = f" and {len(parts) - 5} more" if len(parts) > 5 else ""
            job.push({"type": "line",
                      "text": f"    {name_of(t['path'])}: {', '.join(parts[:5])}{more}"})
        if len(truncated) > 10:
            job.push({"type": "line",
                      "text": f"    ... and {len(truncated) - 10} more cut short"})


def _push_left_out_keys(job, result: dict) -> None:
    """Say how many files looking like key files were left out, and give the page
    their names, when *result* is the owner's and has some."""
    from localm.rag.store import left_out_sentence
    left = result.get("left_out_keys") or []
    if left:
        n = sum(len(k.get("members") or [k]) for k in left)
        job.push({"type": "line", "text": (
            f"  {left_out_sentence(n)} (Info on the Knowledge page lists them)")})
        job.push({"type": "left_out", "keys": left})


async def _write_off_loop(call, request: Optional[Request] = None):
    """Run a blocking collection WRITE on the plugin pool and map a lock refusal
    to 409.

    Every write waits a bounded time for any other process holding the collection
    (localm.rag.collection_lock), so a load-modify-save can legitimately sit for
    seconds. On the single-worker event loop that would stall the whole server, so
    these calls go to the same pool /extract and the headless index path use. 409
    (not 500) because "someone else is writing this collection, try again shortly"
    is exactly a conflict, and the message names the holder. 404 when the collection
    is not there for the caller any more, 403 when the caller may only read it. Only the owner's *request* is told where the lock
    file is; without one the caller counts as not the owner."""
    from localm.rag import CollectionLockedError, NotThere, OnlyReads
    from localm.rag.collection_lock import without_lock_file
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(get_plugin_executor(), call)
    except NotThere as e:
        raise HTTPException(404, str(e)) from e
    except OnlyReads as e:
        raise HTTPException(403, str(e)) from e
    except CollectionLockedError as e:
        import localm.inference.http_server as _hs
        said = str(e)
        if request is None or not _hs.caller_is_operator(request):
            said = without_lock_file(said)
        raise HTTPException(409, said) from e


@_search_router.get("/api/rag/collections")
async def rag_collections(request: Request):
    """List every collection's stats.

    ``Collection.peek_stats()`` answers from meta.json alone (see its docstring
    and the cache _save() writes), which is both cheap AND correct - not a coarser
    approximation, the SAME numbers a full load would produce, just already known.
    That is what every collection uses once it has been saved even once under this
    code. Calling ``Collection(n).stats()`` directly instead would run ``_load()``
    for every collection, parsing ALL of chunks.jsonl and vectors.json just to
    report counts, and freeze every other in-flight request on the single-worker
    loop for seconds; this endpoint has no write to protect, so nothing here needs
    that cost.

    A collection that predates the cache (never resaved under this code) falls
    back to the real, full stats(), run OFF the loop so it no longer stalls the
    loop completely. That fallback is not free even off the loop: json.loads on a
    large vectors.json is CPU-bound C code that does not release the GIL, so it
    still slows other requests through GIL contention.

    The cold path goes through ``Collection.load_and_maybe_backfill()`` rather
    than a plain ``Collection(n)`` construction - same full load, same cost this
    call was already paying, plus an opportunistic attempt (under a non-blocking
    ``collection_write_lock(..., timeout=0)``, skipping quietly if busy) to write
    the ``_stats_cache`` block from what THIS load just read, so the NEXT listing
    of the same collection is cheap. Without it a collection that is written once
    and only ever LISTED afterwards would stay on the fallback indefinitely. See
    that method's own docstring for why the lock is acquired before the load
    rather than after, which is what makes the backfilled values provably
    consistent with disk.

    For a key that is not the owner's the numbers do not count the key files
    (``Collection.detail`` with *sender*), a collection it is not shown is left out, and each
    one has ``may_write`` (``_may_write``)."""
    from localm import auth, scopes
    from localm.inference.embedder import loaded_dim
    from localm.rag import Collection, collection_names
    from localm.rag.store import collection_dir, only_keys
    loop = asyncio.get_running_loop()
    sender = _caller(request)["sender"]
    owner = sender is None

    def read() -> dict:
        peeked: dict = {}
        for n in collection_names():
            told = Collection.peek_stats(n) if owner else Collection.peek_detail(n, sender=sender)
            if told is None:
                coll = Collection.load_and_maybe_backfill(n)
                told = coll.stats() if owner else coll.detail(sender=sender)
            peeked[n] = told
        return peeked

    peeked = await loop.run_in_executor(get_plugin_executor(), read)
    # loaded_dim() answers from whatever embedder is already resident and never
    # loads one. Executor-offloaded because it blocks on the same embedder lock a
    # concurrent model load can hold for its full duration. It is None when nothing
    # is loaded, which leaves every collection's dim_mismatch None.
    active_dim = await loop.run_in_executor(get_plugin_executor(), loaded_dim)
    keys = auth.keys_for(scopes.RAG_SEARCH) if owner else {}

    def still_there() -> list:
        """What was not deleted, or closed to the key, while the rest was read."""
        return [n for n in peeked if peeked[n] and (collection_dir(n) / "meta.json").is_file()
                and Collection.is_there_for(n, sender)]
    names = await loop.run_in_executor(get_plugin_executor(), still_there)
    if not owner:
        names.sort(key=lambda n: peeked[n]["name"])
        for n in names:
            del peeked[n]["docs"]
    for n in names:
        peeked[n]["dim_mismatch"] = _dim_mismatch(peeked[n], active_dim)
        if owner:
            peeked[n].update(_access(only_keys(n), keys))
        else:
            peeked[n]["may_write"] = _may_write(n, request)
    return {"collections": [peeked[n] for n in names]}


@_add_router.post("/api/rag/collections")
async def rag_create(req: RagCreateRequest, request: Request):
    from localm.rag import Collection, NameTaken
    sender = _caller(request)["sender"]

    def look() -> tuple:
        coll = Collection(req.name.strip())
        return coll, coll.exists() and coll.is_shown_to(sender)
    try:
        coll, there = await asyncio.get_running_loop().run_in_executor(get_plugin_executor(), look)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if there:
        raise HTTPException(409, f"Collection already exists: {coll.name}")

    def create() -> dict:
        coll.create(sender)
        return coll.stats() if sender is None else {
            k: v for k, v in coll.detail(sender=sender).items() if k != "docs"}
    # Off the loop like every other write: create() takes the collection write
    # lock (it can race a delete of the same name), so it can block.
    try:
        return await _write_off_loop(create, request)
    except NameTaken as e:
        raise HTTPException(409, str(e)) from e


@_search_router.get("/api/rag/collections/{name}")
async def rag_detail(name: str, request: Request):
    """Same shape as rag_collections (``stats()`` fields) plus ``docs``, and
    ``left_out`` for the owner (``Collection.left_out``). Same cheap-versus-fallback
    split and the same ``load_and_maybe_backfill()`` cold path - see its docstring.
    ``docs()`` is meta.json-only and cheap; it is ``stats()``'s eager
    ``Collection(name)`` construction that would pay a full-corpus read just for
    this page. The owner gets of ``sent_by`` the number, any other key what
    it is shown (``Collection.detail`` with *sender*) and ``may_write`` (``_may_write``)."""
    from localm import auth, scopes
    from localm.inference.embedder import loaded_dim
    from localm.rag import Collection
    loop = asyncio.get_running_loop()
    sender = _caller(request)["sender"]
    await _require_shown(name, request)

    def read():
        peeked = Collection.peek_detail(name, sender=sender)
        if peeked is not None:
            return peeked
        try:
            coll = Collection.load_and_maybe_backfill(name)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if not coll.exists():
            raise HTTPException(404, f"No such collection: {name}")
        return coll.detail(sender=sender)
    peeked = await loop.run_in_executor(get_plugin_executor(), read)
    await _require_shown(name, request)
    if not peeked:
        raise HTTPException(404, f"No such collection: {name}")
    if sender is not None:
        peeked["name"] = name
        peeked["may_write"] = _may_write(name, request)
    else:
        from localm.rag.store import only_keys
        peeked.update(_access(only_keys(peeked["name"]), auth.keys_for(scopes.RAG_SEARCH)))
    # Best-effort, never a load.
    active_dim = await loop.run_in_executor(get_plugin_executor(), loaded_dim)
    peeked["dim_mismatch"] = _dim_mismatch(peeked, active_dim)
    for doc in peeked["docs"] if sender is None else ():
        for mark in ("by", "limited", "file_of"):
            doc.pop(mark, None)
        if "sent_by" in doc:
            doc["sent_by"] = len(doc["sent_by"])
    return peeked


def _access(only_keys: Optional[dict], keys: dict) -> dict:
    """Who may use a collection with the list *only_keys*, for the owner, as ``access``: ``who`` ("all",
    "owner" or "keys") and ``keys``, each of *keys* (``auth.keys_for``) with a right to
    Knowledge or on the list, but for one that may do everything (ADMIN), as ``{"id", "name",
    "right", "may"}``: its right to Knowledge (``scopes.knowledge_right``), and "read", "write"
    or None, as the list and its right say (``scopes.knowledge_choice``). Empty when there are no keys."""
    from localm import scopes

    def tell(h: str, k: dict) -> dict:
        held = set(k["scopes"])
        may = "write" if only_keys is None else only_keys.get(h)
        return {"id": k["id"], "name": k["name"], "right": scopes.knowledge_right(held),
                "may": may and scopes.knowledge_choice(held, may)}

    told = [tell(h, k) for h, k in keys.items()
            if k["holds"] or h in (only_keys or ()) and scopes.ADMIN not in k["scopes"]]
    if not told:
        return {}
    who = "all" if only_keys is None else "keys" if any(k["may"] for k in told) else "owner"
    return {"access": {"who": who, "keys": told}}


_access_lock = threading.Lock()


@_router.put("/api/rag/collections/{name}/access")
async def rag_access(name: str, req: RagAccessRequest, request: Request):
    """Set who may use the collection besides the owner: every key with Knowledge ("all"),
    nobody ("owner") or the keys with the ids ``keys`` ("keys"), each to "read" or to "write".
    With ``before``, the ``access`` last seen, 409 when that has changed since. Owner only."""
    import localm.inference.http_server as _hs
    from localm import auth, scopes
    from localm.rag import set_access
    from localm.rag.store import only_keys
    if not _hs.caller_is_operator(request):
        raise HTTPException(403, "Only the owner sets who may use a collection.")
    name = _get_collection_unloaded(name).name
    keys = auth.keys_for(scopes.RAG_SEARCH)
    held = only_keys(name)
    if unknown := set(req.keys) - {k["id"] for h, k in keys.items() if k["holds"] or h in (held or ())}:
        raise HTTPException(400, f"No key with Knowledge has this id: {', '.join(sorted(unknown))}")
    only = None if req.who == "all" else {
        h: scopes.knowledge_choice(set(k["scopes"]), req.keys[k["id"]]) for h, k in keys.items()
        if req.who == "keys" and k["id"] in req.keys}

    def save() -> bool:
        with _access_lock:
            if req.before is not None and req.before != _access(only_keys(name), keys).get("access"):
                return False
            set_access(name, only)
            return True
    try:
        if not await _write_off_loop(save, request):
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=409, content={
                "reason": "changed_elsewhere",
                "detail": f"Nothing was changed: who may use '{name}' was changed elsewhere in the meantime."})
    except OSError as e:
        raise HTTPException(409, f"Nothing was changed for '{name}': the choice could not be saved ({e.strerror or e}).") from e
    return _access(only_keys(name), keys)


@_add_router.delete("/api/rag/collections/{name}")
async def rag_delete(name: str, request: Request):
    from localm.rag import InUse, NotYours, check_collection_name, delete_collection
    from localm.rag.store import collection_dir
    try:
        checked_name = check_collection_name(name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    # A cheap meta.json-presence check, matching delete_collection's own, never a full
    # Collection() load. See test_rag_delete_does_not_load_collection.
    if not (collection_dir(checked_name) / "meta.json").is_file():
        raise HTTPException(404, f"No such collection: {name}")
    await _require_write(name, request)
    try:
        who = _caller(request)
        left: dict = {}
        if not await _write_off_loop(lambda: delete_collection(
                name, **who, on_left=lambda: left.update(
                    note=f"Not all files could be deleted: {name}")), request):
            raise HTTPException(404, f"No such collection: {name}")
    except NotYours as e:
        raise HTTPException(403, str(e)) from e
    except InUse as e:
        raise HTTPException(409, str(e)) from e
    except OSError as e:
        raise HTTPException(409, f"Delete failed: {e.strerror or e}") from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"status": "deleted", "name": name, **left}


def _same_name_question(conflicts: dict, req) -> Optional[dict]:
    """The 409 body that asks what becomes of the documents *conflicts*
    (``Collection.upload_conflicts``), None when *req* has answered it."""
    seen = hashlib.sha256(repr(sorted(conflicts.items())).encode("utf-8", "replace")).hexdigest()[:16]
    if not conflicts or req.same_name == "keep" or req.same_name and req.seen in (None, seen):
        return None
    names = sorted(key.removeprefix("upload:") for key in conflicts)
    return {"needs_confirm": True, "reason": "same_name", "names": names, "seen": seen, "detail": (
        f"This collection holds another text under the same name: {', '.join(names[:5])}"
        + (f" and {len(names) - 5} more" if len(names) > 5 else "") + ". LocaLM does not keep "
        'uploaded files. Send "same_name": "replace" to delete the earlier text, or "keep" to '
        "save the new file beside it under a name with a number.")}


def _refuse_reindex(req, who: dict) -> None:
    """403 for ``reindex`` from a key that may change only what it added."""
    if req.reindex and who["limited"]:
        raise HTTPException(403, "This key cannot re-index a collection.")


async def _unconfirmed_vector_loss(name: str, req, embed_fn, request: Request):
    """The 409 ``needs_confirm`` answer when *req* re-indexes (``reindex``) a
    collection that has embeddings without being able to recompute them and the
    caller has not sent ``confirm: true``; None otherwise. The store refuses
    the same re-index on its own, so this only answers early and says how to
    proceed."""
    if not req.reindex or req.confirm or embed_fn is not None:
        return None
    coll = await _get_collection_off_loop(name, request)
    if not coll.stats().get("has_vectors"):
        return None
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=409, content={
        "needs_confirm": True,
        "reason": "drops_embeddings",
        "detail": (f"'{name}' currently has semantic (hybrid) search. "
                   + ("Re-indexing without an embedding model available "
                      if req.embed else "Re-indexing without embeddings ")
                   + "will remove the existing embeddings for every "
                     "re-indexed document (it goes back to BM25/lexical-only "
                     "until re-embedded). Send confirm: true to do it.")})


@_add_router.post("/api/rag/collections/{name}/add")
async def rag_add(name: str, req: RagAddRequest, request: Request):
    from localm.rag import CollectionLockedError
    from localm.rag._store.shown import namer, plain_name, told_a_key
    coll = _get_collection_unloaded(name)
    await _require_write(name, request, coll)
    import localm.inference.http_server as _hs
    owner = _hs.caller_is_operator(request)
    who = _caller(request)
    if req.key_files and not owner:
        raise HTTPException(403, "Only the owner can add files that look like keys, "
                                 "passwords or certificates.")
    _refuse_reindex(req, who)
    paths = [Path(p).expanduser() for p in req.paths if p.strip()]
    if len(paths) > 50:
        # Bounds the number of top-level paths, not the files within a directory
        # tree. Mirrors /upload's 50-file cap.
        raise HTTPException(400, "Too many paths in one request (max 50)")
    if not paths:
        raise HTTPException(400, "No paths given")
    # Confinement runs before anything touches the filesystem, so an out-of-policy
    # path gets the same answer whether or not it exists. Confines API-driven
    # indexing under the owner's policy (whitelist/blacklist, plus the always-denied
    # credential folders). A whitelist miss is offered back to
    # the owner as "add these folders and continue" (409); a hard denial (credential
    # folder or an explicit deny-list entry) is refused (400). Only the
    # owner may widen the allow-list, so a non-owner shared key gets 403 for a miss.
    #
    # A caller whose key carries its own rag_roots allowlist is confined to exactly
    # those folders instead of the global policy; effective_rag_roots resolves to []
    # for the owner/ADMIN and for any key that never had one set.
    from localm.rag.store import (confine_index_path, indexing_policy,
                                  ConfinementError)
    from localm.rag.extract import is_key_file
    from localm.inference.http_server import effective_rag_roots
    key_roots = effective_rag_roots(request)
    if who["limited"] and not key_roots:
        raise HTTPException(403, "This key can upload files. It has no folders on the "
                                 "computer LocaLM runs on.")
    policy = indexing_policy(key_roots=key_roots, owner=owner, sender=who["sender"])
    addable: list[str] = []
    blocked: list[str] = []
    confined: list[Path] = []
    named_keys: list[str] = []
    missing: list[str] = []

    def _check() -> None:
        for p in paths:
            try:
                rp = confine_index_path(p, policy)
            except ConfinementError as e:
                (addable if e.reason == "outside_allowed" else blocked).append(
                    str(e.path) if e.reason == "outside_allowed" else str(e))
                continue
            # Existence is only probed on paths that passed confinement.
            confined.append(rp)
            if is_key_file(p):
                named_keys.append(str(rp))
            if not rp.exists():
                missing.append(str(rp))

    await asyncio.get_running_loop().run_in_executor(get_plugin_executor(), _check)
    if blocked:
        raise HTTPException(400, "; ".join(blocked[:5] if owner else [told_a_key(b, {}) for b in blocked[:5]]))
    if addable:
        if owner:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=409, content={
                "needs_consent": True,
                "reason": "outside_allowed",
                "addable": sorted(set(addable)),
                "detail": "These folders are outside your allowed indexing "
                          "folders. Add them and index?"})
        raise HTTPException(
            403, "These folders are outside the allowed indexing folders, and "
            "only the owner can widen the list: "
            + ", ".join(sorted({plain_name(p, [p]) for p in addable})[:5]))
    # Everything below acts on the confined, resolved paths the check returned,
    # never on the caller's original strings. The store's own confinement re-runs
    # under the collection lock and resolves identically.
    paths = confined
    if missing:
        said = missing if owner else [plain_name(p, [p]) for p in missing]
        raise HTTPException(400, f"Not found: {', '.join(said[:5])}")
    embed = req.embed
    self_embed, self_classify, self_describe = _self_services(request)
    self_transcribe = _self_transcriber(request)
    # A limited key does not choose this: its documents would lessen the search for all.
    embed_fn = self_embed if embed or who["limited"] else None
    unconfirmed = await _unconfirmed_vector_loss(name, req, embed_fn, request)
    if unconfirmed is not None:
        return unconfirmed
    # The jobs kernel is always present, so a headless server also gets the streamed
    # background job and a {"job_id": ...} response.
    jobs = _require_jobs(request)

    def _index(job):
        name_of = str
        if who["sender"] is not None:
            # Another key is told names from the folders it sent, which all these files lie in.
            sent = [str(p) for p in paths]
            names, name_of = {p: plain_name(p, [p]) for p in sent}, namer(sent)
            _tell_a_key(job, lambda text: told_a_key(text, names))
        try:
            result = coll.add_paths(
                paths, embed_fn=embed_fn, classify_fn=self_classify,
                describe_image_fn=_describer_with_notes(self_describe, _job_progress(job, coll)),
                transcribe_audio_fn=_transcriber_reporting(self_transcribe, _job_progress(job, coll)),
                policy=policy, force=req.reindex, allow_vector_loss=req.confirm,
                key_files=req.key_files, named_keys=named_keys,
                on_progress=_job_progress(job, coll), **who)
        except (ValueError, CollectionLockedError) as e:
            # e.g. an embedding-model dimension change, or another process still
            # writing this collection: report on the stream rather than crash.
            job.push({"type": "line", "text": f"error: {e}{_loss_hint(e)}"})
            return False
        # The indexing work itself is done: mark the outcome before the reporting
        # tail below, so a failure there cannot misreport a completed index.
        job.mark_outcome("done")
        _push_index_summary(job, result, owner, name_of)
        if not owner:
            job.push({"type": "line", "text": _KEY_FILES_OWNER_ONLY})
        return True

    from localm.inference.http_server import principal_id
    job = jobs.start_fn("rag-index", _index, owner=principal_id(request))
    return {"job_id": job.id}


@_router.post("/api/rag/collections/{name}/look")
async def rag_look(name: str, request: Request):
    """Look through the collection's folders again and record what they hold that
    it does not (``left_out`` of the detail route). Indexes nothing. Owner only.
    Runs as a background job."""
    from localm.rag import CollectionLockedError
    import localm.inference.http_server as _hs
    if not _hs.caller_is_operator(request):
        raise HTTPException(403, "Only the owner can see what was left out.")
    coll = _get_collection_unloaded(name)
    jobs = _require_jobs(request)
    from localm.rag.store import indexing_policy, left_out_sentence
    policy = indexing_policy(owner=True)

    def _look(job):
        try:
            left = coll.look(policy=policy, on_progress=_job_progress(job, coll))["keys"]
        except (ValueError, CollectionLockedError) as e:
            job.push({"type": "line", "text": f"error: {e}"})
            return False
        n = sum(len(k.get("members") or [k]) for k in left)
        job.push({"type": "line", "text": f"done: {left_out_sentence(n)}"})
        return True

    job = jobs.start_fn("rag-look", _look, owner=_hs.principal_id(request))
    return {"job_id": job.id}


@_add_router.post("/api/rag/collections/{name}/upload")
async def rag_upload(name: str, req: RagUploadRequest, request: Request):
    """Ingest documents UPLOADED from the caller's OWN DEVICE into the collection.

    Unlike /add, this reads NO server path - the bytes are in the request - so it
    needs no host filesystem access and no path confinement (whitelist/blacklist
    does not apply to the caller's own files). This is the per-device path for a
    client (a phone, a scoped key) that cannot browse the server disk. Held to the
    rag scope like the rest of the plugin. The whole request body is bounded up
    front (MAX_REQUEST_BODY_BYTES, from Content-Length before buffering); per-file
    and per-request caps are then checked on the base64 STRING length BEFORE
    decoding, so no oversized payload is ever materialized in memory; a zip bomb is
    caught during extraction.

    The folders of a key (rag_roots) do not limit what it uploads."""
    from localm.rag import CollectionLockedError
    coll = _get_collection_unloaded(name)
    await _require_write(name, request, coll)
    if not req.files:
        raise HTTPException(400, "No files given")
    if len(req.files) > 50:
        raise HTTPException(400, "Too many files in one upload (max 50)")
    import localm.inference.http_server as _hs
    owner, sender = _hs.caller_is_operator(request), _hs.principal_id(request)
    who = _caller(request)
    _refuse_reindex(req, who)
    if req.key_files and not owner:
        raise HTTPException(403, "Only the owner can send key_files. The files of this "
                                 "upload go in whole without it.")
    if req.into and not owner:
        raise HTTPException(403, "Only the owner can send into.")
    if req.into and (len(req.files) != 1 or not req.into.startswith("upload:")):
        raise HTTPException(400, "Send one file with into, and in it the name of an uploaded document.")
    # base64 is ~4/3 of the decoded size, so the string length bounds the decoded
    # size without decoding first. validate=True keeps that ratio exact.
    _B64_PER_FILE = 40_000_000      # ~30 MB decoded
    _B64_PER_REQUEST = 134_000_000  # ~100 MB decoded
    uploads: list = []
    b64_total = 0
    for item in req.files:
        b64_total += len(item.content_b64)
        if len(item.content_b64) > _B64_PER_FILE:
            raise HTTPException(413, f"File too large (max 30 MB): {item.filename}")
        if b64_total > _B64_PER_REQUEST:
            raise HTTPException(413, "Upload too large (max 100 MB per request)")
        try:
            data = base64.b64decode(item.content_b64, validate=True)
        except Exception as exc:
            raise HTTPException(400, f"content_b64 is not valid base64: {item.filename}") from exc
        uploads.append({"filename": item.filename, "data": data})
    elsewhere, conflicts = await asyncio.get_running_loop().run_in_executor(get_plugin_executor(), lambda: (
        bool(req.into) and coll.belongs_to_another(uploads[0]["data"], req.into),
        coll.upload_conflicts(uploads, **who, into=req.into)))
    if elsewhere:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=409, content={"reason": "other_document", "detail": (
            f"This is not the file \"{str(req.into).removeprefix('upload:')}\" was made from, but that of another "
            "document of this collection. Nothing was added.")})
    question = _same_name_question(conflicts, req)
    if question is not None:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=409, content=question)
    # The whole request is already decoded here, so the job reports a real
    # denominator from its first event. add_uploads has no per-file progress signal,
    # so this is a single t=0 report of the total.
    upload_bytes_total = sum(len(u["data"]) for u in uploads)

    embed = req.embed
    self_embed, self_classify, self_describe = _self_services(request)
    self_transcribe = _self_transcriber(request)
    # A limited key does not choose this: its documents would lessen the search for all.
    embed_fn = self_embed if embed or who["limited"] else None
    unconfirmed = await _unconfirmed_vector_loss(name, req, embed_fn, request)
    if unconfirmed is not None:
        return unconfirmed
    # An upload streams as a background job.
    jobs = _require_jobs(request)

    def _index(job):
        if who["sender"] is not None:
            _tell_a_key(job, coll.told_for(who["sender"])[1])
        job.progress(phase="uploading", done=0, total=len(uploads), unit="files",
                     total_bytes=upload_bytes_total)
        try:
            result = coll.add_uploads(
                uploads, embed_fn=embed_fn, classify_fn=self_classify,
                describe_image_fn=_describer_with_notes(self_describe, _job_progress(job, coll)),
                transcribe_audio_fn=_transcriber_reporting(self_transcribe, _job_progress(job, coll)),
                force=req.reindex, allow_vector_loss=req.confirm,
                owner=owner, key_files=req.key_files, on_progress=_job_progress(job, coll),
                may_replace=conflicts if req.same_name == "replace" else {}, into=req.into, **who)
        except (ValueError, CollectionLockedError) as e:
            # A dimension change, or another process still writing this collection:
            # reported on the stream rather than a crash.
            job.push({"type": "line", "text": f"error: {e}{_loss_hint(e)}"})
            return False
        # The upload work itself is done: mark the outcome before the reporting
        # tail below.
        job.mark_outcome("done")
        _push_index_summary(job, result, owner)
        return True

    job = jobs.start_fn("rag-upload", _index, owner=sender)
    return {"job_id": job.id}


def _rerank_disclosure(request: Request, cfg: dict,
                       note: Optional[str]) -> tuple[str, Optional[str]]:
    """``(configured reranker, note)`` as the caller of *request* may see them.

    The first is the ``rag_rerank_model`` setting, "" when no reranker is named.
    A caller other than the local operator gets "(set by the owner)" for a value
    that is not a registered model name (it can be a filesystem path), and a
    *note* that does not repeat it."""
    from localm.config import load_registry
    from localm.inference import http_server as _hs

    named = str(cfg.get("rag_rerank_model") or "").strip()
    if named == "localm":
        named = ""
    if not named or _hs.caller_is_operator(request) or named in load_registry():
        return named, note
    if note:
        note = "the reranker the owner named is not a registered model"
    return "(set by the owner)", note


@_search_router.post("/api/rag/collections/{name}/query")
async def rag_query(name: str, req: RagQueryRequest, request: Request):
    from localm.rag import check_collection_name
    try:
        check_collection_name(name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not req.query.strip():
        raise HTTPException(400, "Empty query")
    k = max(1, min(req.k, 20))
    import localm.inference.http_server as _hs
    owner, sender = _hs.caller_is_operator(request), _hs.principal_id(request)
    self_embed, _, _ = _self_services(request)
    loop = asyncio.get_running_loop()

    def _execute():
        coll = _get_collection(name, None if owner else sender)
        if not owner and not coll.is_shown_to(sender):
            raise HTTPException(404, f"No such collection: {name}")
        if not owner:
            coll = coll.open_view(sender)
        from localm.config import load_config
        from localm.rag.rerank import rerank_plan
        cfg = load_config()
        plan = rerank_plan(cfg, enabled=req.rerank)
        note = _rerank_disclosure(request, cfg, plan.note)[1]
        hits = coll.query(req.query, k=k, embed_fn=self_embed,
                          relevant_only=req.relevant_only, **plan.query_kwargs(),
                          context=(req.context or "")[:_QUERY_CONTEXT_CHARS])
        hits = coll.as_shown(hits, None if owner else sender)
        reranked = any("rerank_score" in h for h in hits)
        return (_neutralise_hits(hits), plan.model if reranked else None,
                coll.rerank_degrade_reason or note, coll.context_applied)

    # Defang control/frame tokens in the untrusted chunk text before it can be
    # spliced into a chat prompt. Runs inside the executor, with the query and
    # collection load, so unbounded CPU does not stall the event loop.
    hits, rerank_model, rerank_note, context_used = await loop.run_in_executor(
        get_plugin_executor(), _execute)
    return {"collection": name, "query": req.query, "hits": hits,
            "relevant_only": req.relevant_only, "reranked": rerank_model is not None,
            "rerank_model": rerank_model, "rerank_note": rerank_note,
            "context_used": context_used}


@_search_router.get("/api/rag/rerank")
async def rag_rerank_status(request: Request):
    """Whether Knowledge results are reranked, for the Knowledge page.

    Reads the config and the model registry; never loads a model. ``enabled`` is
    the ``rag_rerank`` setting, ``installed`` the registered reranker names,
    ``model`` the one a query would use (None when it would not rerank) and
    ``note`` why a wanted rerank cannot run. ``configured`` is the
    ``rag_rerank_model`` setting as :func:`_rerank_disclosure` gives it to this
    caller and ``can_change`` whether the caller may write these settings."""
    from localm import scopes
    from localm.inference import http_server as _hs

    can_change = _hs.caller_grants(request, scopes.CONFIG_WRITE)
    loop = asyncio.get_running_loop()

    def _state():
        from localm.config import load_config
        from localm.inference import reranker
        from localm.rag.rerank import rerank_plan
        cfg = load_config()
        plan = rerank_plan(cfg)
        configured, note = _rerank_disclosure(request, cfg, plan.note)
        return {"enabled": bool(cfg.get("rag_rerank", True)),
                "installed": reranker.registered_rerankers(),
                "model": plan.model, "candidates": plan.candidates,
                "note": note,
                "configured": configured,
                "can_change": can_change}

    return await loop.run_in_executor(get_plugin_executor(), _state)


@_router.post("/api/rag/collections/{name}/reembed")
async def rag_reembed(name: str, request: Request):
    """Recompute this collection's vectors with the CURRENT embedding model.

    The GUI answer to "I changed the embedding model and now my collection refuses
    everything". Works from the chunk text already in chunks.jsonl, so no source
    file has to still exist - which is what separates it from the reindex button
    (add with force=True), that re-reads the originals AND trips the very dimension
    guard the user is trying to get past.

    A background job like add/upload: re-embedding a large collection is minutes of
    model work, so it streams progress rather than blocking the request.
    """
    await _require_write(name, request)
    coll = await _get_collection_off_loop(name, request)
    await _require_shown(name, request, coll)
    jobs = _require_jobs(request)
    sender = _caller(request)["sender"]
    owner = sender is None
    self_embed, _, _ = _self_services(request)
    if self_embed is None:
        raise HTTPException(
            400, "No embedding model is available, so there is nothing to "
                 "re-embed with. Set one on the Knowledge page, or run "
                 "'localm setup-embeddings'.")

    from localm.rag import CollectionLockedError

    def _run(job):
        if not owner:
            _tell_a_key(job, coll.told_for(sender)[1])
        try:
            result = coll.reembed(
                embed_fn=self_embed,
                # Another key gets no progress.
                on_progress=_job_progress(job, coll) if owner else lambda *_a, **_k: _job_progress(job, coll)(""))
        except (ValueError, RuntimeError, CollectionLockedError) as e:
            # reembed only swaps the index in after the whole set is computed and
            # validated, so the previous one is intact.
            job.push({"type": "line",
                      "text": f"error: {e} - the previous index was left untouched"})
            return False
        # The new index is swapped in: mark the outcome before the reporting tail
        # below.
        job.mark_outcome("done")
        job.push({"type": "line",
                  "text": (f"done: {_counted(result['chunks'], 'chunk')} re-embedded at "
                           f"{result['dim']} dimensions with {result['model']}") if owner else "done: re-embedded"})
        return True

    from localm.inference.http_server import principal_id
    job = jobs.start_fn("rag-reembed", _run, owner=principal_id(request))
    return {"job_id": job.id}


@_router.post("/api/rag/collections/{name}/repair")
async def rag_repair(name: str, req: RagRepairRequest, request: Request):
    """The GUI's answer to a "needs repair" badge: re-index every rebuildable
    document in *name*, exactly like ``localm rag repair`` (add with force=True
    from ``coll.documents()``). Job-backed and collection-locked the same way as
    add/upload/reembed - ``coll.add_paths`` takes both locks itself.

    Two things this mirrors from the CLI rather than reinvents:

    Embeddings-loss guard. Repairing without embeddings REMOVES them for every
    re-indexed document. *embed* defaults True so the common case (an embedder is
    loaded) never loses anything silently; when that would still drop existing
    vectors (no embedder available, or *embed* is False, and the collection
    currently has vectors), this returns a ``needs_confirm`` dry-run response
    instead of starting a job - the GUI shows it and re-POSTs with
    ``confirm: true``, the same two-step shape ``rag_embedding_set`` uses for its
    own data-risk confirmation.

    Upload-only documents cannot be rebuilt. The uploaded BYTES are never retained
    (see ``add_uploads``'s docstring), so an ``upload:<name>`` key has no source to
    re-extract from - add_paths() silently drops it (``Path('upload:x').is_file()``
    is always False). A collection with NO rebuildable document at all is refused
    up front with an honest reason, instead of running a job that reports
    "0 re-indexed" as if it had fixed something; a MIXED collection proceeds on
    what it can rebuild and the job log names how many upload-only documents were
    left untouched.

    For any caller but the owner, every recorded source is re-checked against
    that caller's indexing policy (the folder policy, or the key's own
    rag_roots), the same one ``/add`` applies; a refused source is skipped with
    a job line naming the reason. The owner's repair keeps the hard floor only,
    as ``localm rag repair`` does.
    """
    await _require_write(name, request)
    coll = await _get_collection_off_loop(name, request)
    await _require_shown(name, request, coll)
    from localm.inference.http_server import effective_rag_roots
    from localm.rag.store import indexing_policy
    from localm.rag._store.leftout import only_owner_is_told
    import localm.inference.http_server as _hs
    owner = _hs.caller_is_operator(request)
    policy = None if owner else indexing_policy(
        key_roots=effective_rag_roots(request), sender=_caller(request)["sender"])
    loop = asyncio.get_running_loop()
    owner_only = await loop.run_in_executor(get_plugin_executor(), coll.hidden_from, _caller(request)["sender"])

    docs = coll.documents()
    shown = set(docs) - owner_only

    def told(path: str) -> bool:
        return owner or not only_owner_is_told(path, owner_only, shown)

    if owner_only.issuperset(docs):
        detail = (f"'{name}' index is corrupt and has no indexed documents to "
                   "rebuild from." if coll.corrupt else
                   f"'{name}' has no indexed documents.")
        raise HTTPException(400, detail)
    repairable = [d for d in docs if not d.startswith("upload:") and d not in owner_only]
    upload_only = sum(1 for d in docs if d.startswith("upload:") and told(d))
    if not repairable:
        raise HTTPException(
            400,
            f"Every document in '{name}' was added via upload, so localm has "
            "no server-side copy to rebuild from - repair cannot fix it here. "
            "Re-upload the affected file(s) to restore them.")

    self_embed, self_classify, self_describe = _self_services(request)
    self_transcribe = _self_transcriber(request)
    embed_fn = self_embed if req.embed else None
    would_lose_embeddings = embed_fn is None and bool(coll.stats().get("has_vectors"))
    if would_lose_embeddings and not req.confirm:
        return {
            "needs_confirm": True,
            "detail": (
                f"'{name}' currently has semantic (hybrid) search. Repairing "
                + ("without an embedding model available " if req.embed
                   else "without embeddings ")
                + "will remove the existing embeddings for every re-indexed "
                  "document (it goes back to BM25/lexical-only until "
                  "re-embedded)."),
        }

    jobs = _require_jobs(request)
    name_of, said = await loop.run_in_executor(get_plugin_executor(), coll.told_for, _caller(request)["sender"])

    def _run(job):
        from localm.rag import CollectionLockedError
        if not owner:
            _tell_a_key(job, said)
        if upload_only:
            job.push({"type": "line", "text": (
                f"{upload_only} document(s) here were added via upload and "
                "have no server-side source - they cannot be rebuilt and are "
                "left as-is.")})
        from localm.rag.store import (ConfinementError,
                                      _network_drives_allowed_fresh,
                                      confine_index_path, floor_refusal)
        allow_net = _network_drives_allowed_fresh()
        sources = []
        for src in repairable:
            reason = floor_refusal(src, allow_net)
            if not reason and policy is not None:
                try:
                    confine_index_path(src, policy)
                except ConfinementError as e:
                    if e.reason == "secret_file":
                        continue
                    reason = str(e)
            if reason:
                if told(src):
                    job.push({"type": "line", "text": f"skipping {name_of(src)}: {said(reason)}"})
            else:
                sources.append(src)
        if not sources:
            job.push({"type": "line", "text": (
                f"error: '{name}' has no document source that may be "
                "re-indexed.")})
            return False
        try:
            result = coll.add_paths(
                sources, force=True, embed_fn=embed_fn,
                classify_fn=self_classify,
                describe_image_fn=_describer_with_notes(self_describe, _job_progress(job, coll)),
                transcribe_audio_fn=_transcriber_reporting(self_transcribe, _job_progress(job, coll)),
                policy=policy, known_only=True,
                allow_vector_loss=req.confirm,
                on_progress=_job_progress(job, coll))
        except (ValueError, CollectionLockedError) as e:
            job.push({"type": "line", "text": f"error: {e}{_loss_hint(e)}"})
            return False
        job.mark_outcome("done")
        summary = (f"repaired: {result['updated']} re-indexed, "
                   f"{result['added']} added"
                   + (f" - {_counted(result['chunks'], 'chunk')} total" if owner else ""))
        job.push({"type": "line", "text": summary})
        gone = [g for g in result.get("not_found") or [] if told(g)]
        if gone:
            job.push({"type": "line", "text": (
                f"{len(gone)} source(s) no longer exist on disk and were not "
                f"re-indexed; anything already indexed from them is still in "
                f"'{name}'. Remove a document you no longer want from the "
                "collection's document list.")})
            for g in gone[:10]:
                job.push({"type": "line", "text": f"  gone: {name_of(g)}"})
            if len(gone) > 10:
                job.push({"type": "line", "text": f"  ... and {len(gone) - 10} more"})
        _push_not_indexed(job, [{**i, "path": name_of(i["path"])} for i in
                                (result.get("not_indexed") or []) + (result.get("refused") or [])])
        _push_left_out_keys(job, result)
        for f in [f for f in result["failed"] if told(f["path"])][:10]:
            job.push({"type": "line",
                      "text": f"  failed: {name_of(f['path'])}: {said(f['error'])}"})
        return True

    from localm.inference.http_server import principal_id
    job = jobs.start_fn("rag-repair", _run, owner=principal_id(request))
    return {"job_id": job.id}


@_search_router.get("/api/rag/embedding")
async def rag_embedding_status(request: Request):
    """Current embedding-model config + availability, for the Knowledge page's
    embedding picker. Cheap: it never loads a model - `dim` is reported only if one
    is already loaded, `error` carries why the last load failed (if any), and
    `gpu_fallback_reason` carries why the loaded embedder dropped to CPU after a
    native GPU crash (if it did).

    `installed` is a FILE-EXISTENCE answer, so a NON-OWNER caller only gets it for
    a localm-managed identity: a KNOWN_EMBEDDING_MODELS key or a registered model
    name. When `embedding_model` is a bare filesystem path, this reports
    `installed: null` / `status: "unknown"` and withholds the path, because both
    the boolean and the path itself are owner-only information: `embedding_model`
    is admin_only, so GET /v1/config already strips its value for a non-owner, and
    an absolute path also discloses the OS user's directory layout. The owner
    (open mode, or an ADMIN key) sees everything, unchanged. For a caller other
    than the local operator, `error` and `gpu_fallback_reason` are path-scrubbed
    (``http_server.path_formatter``).

    `can_download` tells the GUI whether to offer the one-time "download now"
    action (POST /api/rag/embedding/download): the configured model is an
    internal key that is not on disk (only those are fetchable - a registered
    model or a path has nothing to download), the caller could authorize it - open
    mode, or a key granting config:write, the same scope that governs net_mode
    itself - and the network policy lets it be offered (net_mode, net_deny,
    net_allow; read without looking anything up). UI hint only; the download route
    re-checks everything server-side."""
    import localm.inference.http_server as _hs
    from localm import scopes
    from localm.config import load_config, load_registry
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded)
    from localm.inference.embedder import (
        DEFAULT_EMBEDDING_MODEL, KNOWN_EMBEDDING_MODELS, READ_TIMEOUT_S,
        gpu_fallback_reason, last_error, loaded_dim, resolve_embedding_model_path)
    model = str(load_config().get("embedding_model") or DEFAULT_EMBEDDING_MODEL)
    is_owner = _hs.caller_is_operator(request)
    # A known key is a dict lookup and a registered name is a registry lookup;
    # neither probes a caller-influenced path. Anything else is a raw path and is
    # not stat'd for a non-owner.
    may_answer = is_owner or model in KNOWN_EMBEDDING_MODELS or model in load_registry()
    if may_answer:
        try:
            installed = bool(await run_in_threadpool_bounded(
                resolve_embedding_model_path, allow_download=False, timeout=READ_TIMEOUT_S))
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Could not check the embedding model: {e}") from e
        status = "ready" if installed else "not_installed"
    else:
        # No stat, no path, and no last_error: a load failure message quotes the
        # model spec that is withheld here.
        installed = None
        status = "unknown"
        model = "(set by the owner)"
    can_download = False
    if installed is False and model in KNOWN_EMBEDDING_MODELS:
        from localm.inference.embedder import embedding_download_refusal
        if _hs.caller_grants(request, scopes.CONFIG_WRITE):
            can_download = await asyncio.get_running_loop().run_in_executor(
                get_plugin_executor(), embedding_download_refusal) is None

    # The three embedder readers run off the event loop together: each does
    # `with _LOCK:`, and get_embedder holds that same lock across a process spawn
    # plus a native load (up to 300s). These values are this route's answer, so the
    # call waits for a running load rather than timing out short.
    def _embedder_state():
        return (loaded_dim(), last_error() if may_answer else None,
                gpu_fallback_reason())

    try:
        dim, error, fallback = await run_in_threadpool_bounded(
            _embedder_state, timeout=READ_TIMEOUT_S)
    except ThreadCallTimeout as e:
        # Past READ_TIMEOUT_S the lock is wedged: report that, rather than returning
        # dim: null / error: null, which reads as "nothing loaded, nothing wrong".
        raise HTTPException(504, f"Could not read the embedder state: {e}") from e
    show = _hs.path_formatter(request)
    return {
        "model": model,
        "default": DEFAULT_EMBEDDING_MODEL,
        "internal": list(KNOWN_EMBEDDING_MODELS),
        "installed": installed,
        "dim": dim,
        "error": show(error) if error else error,
        "gpu_fallback_reason": show(fallback) if fallback else fallback,
        "status": status,
        "can_download": can_download,
    }


def _download_reports(job) -> dict:
    """The callbacks of ``resolve_embedding_model_path`` that show a download on *job* and
    end it once the job was cancelled."""
    def on_progress(text: str) -> None:
        job.raise_if_cancelled()
        job.push({"type": "line", "text": text})

    def on_bytes(done: int, total: int) -> None:
        job.raise_if_cancelled()
        job.progress(done=done, total=total, unit="bytes")

    return {"on_progress": on_progress, "on_bytes": on_bytes}


@_router.post("/api/rag/embedding/download")
async def rag_embedding_download(request: Request):
    """One-time download of the CURRENTLY CONFIGURED embedding model, for when
    the network policy does not download it automatically (net_mode ask or
    off; see embedder._download_known).

    Writes NOTHING: unlike POST /api/rag/embedding this never touches the
    `embedding_model` config key (which is why config:write suffices here while
    the model SWITCH stays owner-only - selecting a different file this process
    opens widens a trust boundary; fetching the one already selected does not),
    and the one-download authorization is a call argument
    (``resolve_embedding_model_path(allow_download=True)``) consumed by the job
    - net_mode itself stays exactly as configured for every other network path.
    Gated on config:write, the same scope that could change net_mode itself, so
    a key that could not lift the policy cannot bypass it here either; open
    mode is the trusted local owner. net_mode=off refuses by default, and only
    a real config change lifts it - either net_mode itself, or
    net_allow_model_downloads exempting explicit downloads specifically. Only
    an internal KNOWN_EMBEDDING_MODELS key is fetchable this way - a
    registered model or a
    filesystem path has nothing to download, so those get an honest 409 (the
    model name is quoted only for callers GET /api/rag/embedding would answer,
    same disclosure rule)."""
    import localm.inference.http_server as _hs
    from localm import scopes
    from localm.config import load_config, load_registry
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded)
    from localm.inference.embedder import (
        DEFAULT_EMBEDDING_MODEL, KNOWN_EMBEDDING_MODELS, READ_TIMEOUT_S,
        resolve_embedding_model_path)
    if not _hs.caller_grants(request, scopes.CONFIG_WRITE):
        raise HTTPException(
            403, "Downloading the embedding model needs the config:write scope "
                 "(the same permission that governs the network policy).")
    model = str(load_config().get("embedding_model") or DEFAULT_EMBEDDING_MODEL)
    if model not in KNOWN_EMBEDDING_MODELS:
        is_owner = _hs.caller_is_operator(request)
        shown = model if (is_owner or model in load_registry()) else "(set by the owner)"
        raise HTTPException(
            409, f"The configured embedding model '{shown}' is not one of the "
                 "internal downloadable models, so there is nothing to fetch "
                 "here. Use the embedding picker to select and set up a model "
                 "instead.")
    try:
        present = await run_in_threadpool_bounded(
            resolve_embedding_model_path, allow_download=False, timeout=READ_TIMEOUT_S)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Could not check the embedding model: {e}") from e
    if present:
        return {"status": "already_installed", "model": model}
    from localm.netpolicy import downloads_allowed_when_off, network_mode
    if network_mode() == "off" and not downloads_allowed_when_off():
        from localm.config import net_off_download_refusal
        raise HTTPException(409, net_off_download_refusal("the embedding model was not downloaded"))
    jobs = _require_jobs(request)

    def _run(job):
        from localm.inference.embedder import last_error
        job.push({"type": "line",
                  "text": f"Downloading embedding model '{model}' (one-time)..."})
        try:
            path = resolve_embedding_model_path(allow_download=True, **_download_reports(job))
        except Cancelled:
            raise
        except Exception as e:
            job.push({"type": "line", "text": f"error: download failed ({e})"})
            return False
        if not path:
            job.push({"type": "line", "text":
                      f"error: {last_error() or 'the download was blocked or failed'}"})
            return False
        job.push({"type": "line",
                  "text": f"Ready: '{model}' is installed - semantic search is "
                          "on for new indexing. No settings were changed."})
        # A stop that came after the last byte: the model is installed.
        job.status = "done"
        return True

    from localm.inference.http_server import principal_id
    owner = principal_id(request)
    for job in jobs.running("embedding-model-download"):
        if job.owner == owner and job.label == model:
            return {"job_id": job.id, "model": model}
    job = jobs.start_fn("embedding-model-download", _run, owner=owner, label=model)
    return {"job_id": job.id, "model": model}


@_router.post("/api/rag/embedding")
async def rag_embedding_set(req: EmbeddingModelRequest, request: Request):
    """Select the embedding model, install it if it is an internal key not yet on
    disk (one-click setup - no terminal), then load-and-probe it so the user gets a
    clear answer: ready with its dimension, or a SPECIFIC reason it failed (e.g. it
    is not an embedding model). Runs as a job so a download shows progress. Never
    silently swaps the user's choice - on failure the selection stands and the UI
    offers the internal default.

    Refuses (409) when an ``embed-setup`` job is already running: a second one
    cannot proceed anyway (both block on the embedder's unbounded load locks), and
    queueing it silently leaves two jobs stuck at "Loading and testing the
    model..." with no error. See the comment above ``start_fn``.

    Two-step by *confirm*. Without it (the default), this is a DRY RUN: no config
    write, no embedder reset, no job - just
    ``localm.rag.collection_provenance_report()``'s honest "these collections have
    semantic search today and may be invalidated" answered synchronously and fast
    (see that function's docstring for what it does not assert about the NEW
    dimension). The same report backs the identical dry-run/confirm gate on
    ``PATCH /v1/config`` and ``localm setup-embeddings``, the other two writers of
    this key. With ``confirm: true``, the switch is made. The caller (the GUI) is
    expected to show the dry-run report, let the user confirm, and only then
    re-POST with ``confirm: true``, so the warning lands BEFORE the switch takes
    effect.

    OWNER-ONLY. This writes the `embedding_model` config key, which names a FILE
    THIS PROCESS OPENS and is flagged admin_only in the schema. The route's own
    mount gate is the plugin's `rag` scope, and `rag` is NOT in
    scopes.PRIVILEGED_SCOPES - `--scope chat --scope rag` is offered in docs/cli.md
    as the canonical restricted key - so without this check the plugin route is a
    back door around the owner gate on PATCH /v1/config. Same shape and placement
    as the rag_allowed_roots widening check above: open mode is the trusted local
    owner and passes. The dry-run branch is gated identically:
    it names collections and chunk counts, the same information the confirmed
    switch discloses."""
    model = req.model.strip()
    if not model:
        raise HTTPException(400, "No model given")
    if not _host.caller_is_owner(request):
        raise HTTPException(
            403, "Changing the embedding model requires an owner (admin) key: it "
            "selects a file this process loads, so it widens a trust boundary. "
            "The rag scope alone is not enough.")
    # Refuses a model that cannot be the embedding model (a reranker, a
    # registered model of another type, a chat-model GGUF path) on both the dry
    # run and the confirmed switch.
    from localm.inference.embedder import embedding_model_refusal
    refusal = await asyncio.get_running_loop().run_in_executor(
        get_plugin_executor(), embedding_model_refusal, model)
    if refusal:
        raise HTTPException(400, refusal)

    if not req.confirm:
        from localm.config import load_config
        current_model = str(load_config().get("embedding_model") or "")
        from localm.rag import collection_provenance_note, collection_provenance_report
        unchanged = model == current_model
        affected = [] if unchanged else await asyncio.get_running_loop().run_in_executor(
            get_plugin_executor(),
            lambda: collection_provenance_report(candidate_model=model))
        note = collection_provenance_note(model, affected, unchanged=unchanged)
        return {"needs_confirm": True, "model": model,
                "collections": affected, "note": note}

    jobs = _require_jobs(request)

    def _setup(job):
        from localm.inference.embedder import (
            get_embedder, last_error, reset_embedder, resolve_embedding_model_path)

        def line(t):
            job.push({"type": "line", "text": t})

        # Persist the choice and drop any cached embedder so the running server
        # switches to the new model without a restart.
        _host.set_global_config(request, "embedding_model", model)
        reset_embedder()
        line(f"Selected embedding model: {model}")
        # Resolve, downloading an internal key if it is not on disk yet (the
        # one-click setup). A registered model / path already present is a no-op.
        line("Resolving (downloading if needed)…")
        try:
            path = resolve_embedding_model_path(allow_download=True, **_download_reports(job))
        except Cancelled:
            raise
        except Exception as e:                      # network / HF error
            line(f"error: could not fetch '{model}' ({e}). Check your network "
                 "settings, or switch to the internal default (bge-small-en-v1.5).")
            return False
        if not path:
            why = last_error()
            line(f"error: {why}" if why else
                 f"error: '{model}' is not a known embedding key, a registered "
                 "model, or a GGUF path - or the download was blocked by the "
                 "network policy (net_mode). Pick a model from the list, or the "
                 "internal default (bge-small-en-v1.5).")
            return False
        job.raise_if_cancelled()
        # Load and probe via the shared embedder, so it stays loaded for real use.
        # get_embedder records a load error rather than raising it (surfaced
        # verbatim below) and raises LoadBusyError while another load holds the GPU.
        line("Loading and testing the model…")
        # on_progress=line forwards get_embedder's stage announcements to the job,
        # since this call can run for minutes. _emit_stage swallows anything the
        # sink raises, so a push failure cannot fail a working load.
        from localm.inference.load_lease import LoadBusyError
        try:
            emb = get_embedder(on_progress=line)
        except LoadBusyError as e:
            line(f"error: '{model}' is selected but not loaded yet: {e} Run the "
                 "setup again once the other load has finished.")
            return False
        if emb is None:
            why = last_error() or "the model could not be loaded"
            line(f"error: '{model}' could not produce embeddings ({why}). It may "
                 "not be an embedding model - pick an embedding model from the "
                 "list, or switch to the internal default (bge-small-en-v1.5).")
            return False
        try:
            vecs = emb.embed(["localm embedding self-test"])
            dim = len(vecs[0]) if vecs and vecs[0] else 0
        except Exception as ex:
            line(f"error: '{model}' failed to embed a test string ({ex}). Switch "
                 "to the internal default (bge-small-en-v1.5).")
            return False
        if dim <= 0:
            line(f"error: '{model}' returned empty vectors - it is likely not an "
                 "embedding model. Switch to the internal default "
                 "(bge-small-en-v1.5).")
            return False
        line(f"Ready: {model} ({dim}-dim). Semantic search is on.")
        # The switch is done and verified (config written, embedder loaded, self-test
        # passed): mark the outcome before the impact report below, which reads every
        # collection off disk.
        job.mark_outcome("done")
        # Name what this switch just invalidated. The config write and embedder reset
        # already took effect above, so this is reported, not confirmed up front.
        _MAX_NAMED = 8
        report = _collection_dim_report(dim)
        degrades, unknown = report["degrades"], report["unknown"]
        if degrades:
            shown = degrades[:_MAX_NAMED]
            detail = ", ".join(f"{c['name']} ({c['dim']}-dim, "
                               f"{_counted(c['n_chunks'], 'chunk')})"
                               for c in shown)
            if len(degrades) > _MAX_NAMED:
                detail += f", and {len(degrades) - _MAX_NAMED} more"
            line(f"{len(degrades)} existing collection(s) will fall back to "
                 f"BM25/lexical-only search until re-embedded, because their "
                 f"stored vectors are not {dim}-dim: {detail}. Click 're-embed' "
                 "on each to restore semantic search.")
        if unknown:
            shown = unknown[:_MAX_NAMED]
            names = ", ".join(c["name"] for c in shown)
            if len(unknown) > _MAX_NAMED:
                names += f", and {len(unknown) - _MAX_NAMED} more"
            line(f"{len(unknown)} collection(s) could not be checked against "
                 f"the new model ({names}): their stored vector dimension "
                 "could not be determined. This does not mean they are fine - "
                 "click 're-embed' on each to find out.")
        line("Adding the same documents again does not re-embed unchanged "
             "files - use 're-embed' on a collection below for that.")
        return True

    from localm.inference.http_server import principal_id
    # Refuse a second concurrent setup instead of queueing it behind the first:
    # the loser would wait in get_embedder for the winner's load, up to
    # load_lease.LOAD_WAIT_TIMEOUT_S, with no progress of its own.
    #
    # This check-then-act is atomic only because it sits in an `async def` on the
    # single event loop with no `await` between the check and start_fn below.
    # Adding an await in this window reopens the race.
    #
    # It does not serialise against another process (a terminal
    # `localm setup-embeddings`, or a second server on the same LOCALM_HOME).
    if jobs.has_running("embed-setup"):
        raise HTTPException(
            409, "An embedding-model setup is already running. Wait for it to "
                 "finish (the Knowledge page shows its progress), then try again.")
    job = jobs.start_fn("embed-setup", _setup, owner=principal_id(request))
    return {"job_id": job.id}


@_add_router.post("/api/rag/collections/{name}/remove-doc")
async def rag_remove_doc(name: str, req: RagRemoveDocRequest, request: Request):
    await _require_write(name, request)
    coll = await _get_collection_off_loop(name, request)
    await _require_shown(name, request, coll)
    from localm.rag import NotYours
    who = _caller(request)
    try:
        if not await _write_off_loop(lambda: coll.remove_doc(req.path, **who), request):
            raise HTTPException(404, f"Not in this collection: {req.path}")
    except NotYours as e:
        raise HTTPException(403, str(e)) from e
    return {"status": "removed", "path": req.path}


#: Seconds a folder has to answer, and all flagged documents together, before they count as unknown.
_FOLDER_LOOK_S = 5.0
_DOCS_LOOK_S = 10.0


@_search_router.get("/api/rag/collections/{name}/gone")
async def rag_gone(name: str, request: Request):
    """What the collection holds that is no longer on disk: ``folders`` (``{"folder", "docs"}``),
    ``docs`` (flagged by a re-sync and gone now), ``drives``, the roots of these paths that are not
    there themselves, ``empty``, what was in a folder that is empty now (``{"folder", "docs", "folders"}``;
    maybe a mount point without its drive), and ``unsure``, the folders that did not answer. Only the owner gets the
    folders without documents, those that did not answer, and the key files."""
    from localm.inference._threadpool_timeout import ThreadCallTimeout, run_in_threadpool_bounded
    from localm.rag.store import emptied, is_gone
    coll = await _get_collection_off_loop(name, request)
    await _require_shown(name, request, coll)

    async def look(folder: str) -> Optional[bool]:
        try:
            return await run_in_threadpool_bounded(coll.folder_is_gone, folder, timeout=_FOLDER_LOOK_S)
        except ThreadCallTimeout:
            return None

    roots = coll.roots()
    states = dict(zip(roots, await asyncio.gather(*map(look, roots)), strict=True))
    loop = asyncio.get_running_loop()
    folders, unsure, flagged = await loop.run_in_executor(get_plugin_executor(), coll.gone_folders, states)
    import localm.inference.http_server as _hs
    owner = _hs.caller_is_operator(request)
    if not owner:
        hidden = await loop.run_in_executor(get_plugin_executor(), coll.hidden_from, _hs.principal_id(request))
        folders = {f: [p for p in d if p not in hidden] for f, d in folders.items()}
        flagged = [p for p in flagged if p not in hidden]
    folders = {f: d for f, d in folders.items() if owner or d}
    drives: list = []
    looked: dict = {}
    near: dict = {}
    empty: dict = {}

    def look_at_docs() -> None:
        drives.extend(a for a in sorted({Path(p).anchor for p in [*folders, *flagged]})
                      if not a.startswith("\\\\") and is_gone(a))
        for d in [*folders, *flagged]:
            looked[d] = d in folders or is_gone(d)
            if looked[d] and (at := emptied(d)):
                near[d] = at

    try:
        await run_in_threadpool_bounded(look_at_docs, timeout=_DOCS_LOOK_S)
    except ThreadCallTimeout:
        pass   # the documents without an answer are named by their folders in *unsure*
    states = {d: looked.get(d) for d in flagged}
    unsure += sorted({str(Path(d).parent) for d, state in states.items() if state is None})
    for p, at in list(near.items()):
        entry = empty.setdefault(at, {"folder": at, "docs": [], "folders": []})
        entry["folders"] += [p] if p in folders and p != at else []
        entry["docs"] += folders.pop(p, [p])
    result = {"folders": [{"folder": f, "docs": d} for f, d in folders.items()], "empty": list(empty.values()),
              "docs": [d for d in flagged if states[d] and d not in near], "drives": list(drives), "unsure": unsure if owner else []}
    return result if owner else await loop.run_in_executor(
        get_plugin_executor(), _gone_by_name, result, coll, _hs.principal_id(request))


def _gone_by_name(result: dict, coll, sender: Optional[str]) -> dict:
    """The gone list *result* for the key *sender*: documents and folders by name, no drives.
    An emptied folder above the indexed ones goes by the first of them in it; without one, what
    was in it is listed with the single documents."""
    from localm.rag._store.shown import is_within
    named, roots = coll.told_for(sender)[0], coll.roots()

    def entry(e: dict) -> dict:
        return {key: named(value) if key == "folder" else [named(p) for p in value] for key, value in e.items()}

    empty, loose = [], []
    for e in result["empty"]:
        said = entry(e)
        if any(is_within(e["folder"], root) for root in roots):
            empty.append(said)
        elif said["folders"]:
            empty.append({**said, "folder": said["folders"][0]})
        else:
            loose += said["docs"]
    return {**result, "folders": [entry(e) for e in result["folders"]], "empty": empty,
            "docs": [named(p) for p in result["docs"]] + loose, "drives": []}


@_add_router.post("/api/rag/collections/{name}/remove-gone")
async def rag_remove_gone(name: str, req: RagRemoveGoneRequest, request: Request):
    """Remove exactly the named documents, and for the owner folders, each only when it is still gone."""
    import localm.inference.http_server as _hs
    await _require_write(name, request)
    coll = await _get_collection_off_loop(name, request)
    await _require_shown(name, request, coll)
    owner, who = _hs.caller_is_operator(request), _caller(request)
    return await _write_off_loop(
        lambda: coll.remove_gone(req.docs, req.folders if owner else [], **who), request)


@_search_router.post("/api/rag/extract")
async def rag_extract(req: RagExtractRequest):
    """Uploaded chat attachment -> plain text, entirely in memory."""
    from localm.rag import ExtractError, extract_bytes
    from localm.rag.attachment import refusal_text
    # Reject from the base64 string length before decoding, so a huge attachment
    # cannot double peak memory during b64decode.
    if len(req.content_b64) > 40_000_000:      # ~30 MB decoded
        raise HTTPException(413, "Attachment too large (max 30 MB)")
    try:
        data = base64.b64decode(req.content_b64, validate=True)
    except Exception as exc:
        raise HTTPException(400, "content_b64 is not valid base64") from exc
    if len(data) > 30_000_000:
        raise HTTPException(413, "Attachment too large (max 30 MB)")
    # Extraction walks an archive's members and can take tens of seconds on a large
    # or crafted upload, so it runs on the plugin pool rather than inline on the
    # event loop. The plugin pool is kept off the inference pool so extraction
    # requests cannot starve chat completions.
    loop = asyncio.get_running_loop()
    try:
        text = await loop.run_in_executor(
            get_plugin_executor(), extract_bytes, data, req.filename)
    except ExtractError as e:
        raise HTTPException(422, refusal_text(e, req.filename)) from e
    # No cap unless one was asked for; the 30 MB byte guard above is the memory bound.
    if req.max_chars is None:
        return {"filename": req.filename, "text": text,
                "chars": len(text), "truncated": False}
    max_chars = max(500, min(req.max_chars, 200_000))
    return {"filename": req.filename,
            "text": text[:max_chars],
            "chars": len(text),
            "truncated": len(text) > max_chars}


_host: Any = None


def register(host) -> None:
    global _host
    _host = host
    from localm import scopes
    host.mount_router(_router)
    host.mount_router(_add_router, scopes.RAG_ADD)
    host.mount_router(_search_router, scopes.RAG_SEARCH)
    host.on_startup(lambda: threading.Thread(target=_learn_places, name="rag-places", daemon=True).start())


def _learn_places() -> None:
    """Find out where the data folder has been (``learn_places``). A failure is logged."""
    try:
        from localm.rag._store.places import learn_places
        learn_places()
    except Exception:
        logger.exception("rag: could not look where the data folder has been")


def unregister() -> None:
    pass
