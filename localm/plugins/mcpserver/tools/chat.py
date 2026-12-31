# SPDX-License-Identifier: AGPL-3.0-or-later
"""MCP tools that generate with a local model: ``chat`` and ``embed``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .. import server as _srv
from ..server import (EngineCache, ModelEvictedError, ModelLoadSkipped, _quiet_stdout,
                      _text_result)
from localm.inference.protocol import CUT_SHORT_NOTE, REPEATED_NOTE, status_code_of
from ._common import MODEL_PARAM

# Largest image file the chat tool reads from disk.
MAX_IMAGE_BYTES = 20 * 1024 * 1024

_CAPABILITY_WORDS = {"vision": "reading images", "tool_use": "structured tool calls",
                     "reasoning": "reasoning", "context_length": "a longer conversation"}


def _image_part(ref: str) -> dict:
    """An OpenAI ``image_url`` content part for *ref*: a ``data:image/...`` URI
    as given, or a local image file read into one. Raises ValueError for a
    UNC or device path, a missing or oversized file, or a file that is not an
    image by name."""
    import base64
    import mimetypes
    from localm.pathsafe import is_unc_or_device_path
    if not isinstance(ref, str) or not ref:
        raise ValueError("each image must be a file path or a data: URI")
    if ref.startswith("data:"):
        if not ref.startswith("data:image/"):
            raise ValueError("a data: URI image must be data:image/...")
        return {"type": "image_url", "image_url": {"url": ref}}
    if is_unc_or_device_path(ref):
        raise ValueError(f"image {ref!r} must be a local file, not a UNC or device path")
    p = Path(ref).expanduser()
    if not p.is_file():
        raise ValueError(f"image file not found: {ref}")
    mime = mimetypes.guess_type(p.name)[0] or ""
    if not mime.startswith("image/"):
        raise ValueError(f"{ref} is not an image file")
    size = p.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"{ref} is {size} bytes, over the {MAX_IMAGE_BYTES}-byte limit")
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def routing_note(decision) -> Optional[str]:
    """One line naming the model that answered and why, and what that model
    still lacks when no installed model had every need, for a routed
    *decision*, with the models skipped because their last load failed. For a
    decision that was not routed, the line says why no other model answered
    when a model was skipped or failed to load; None otherwise."""
    if decision is None:
        return None
    if not decision.routed:
        if decision.suggested and not decision.pinned:
            return f"[{decision.describe()}]"
        if decision.pinned or not (decision.skipped or decision.load_errors):
            return None
        return f"[{decision.describe()}]"
    needs = ", ".join(_CAPABILITY_WORDS.get(g, g) for g in sorted(decision.gaps))
    note = (f"answered by {decision.resolved}: {decision.current} lacks "
            f"{needs or 'what this request needed'}")
    if decision.unmet:
        lacking = ", ".join(_CAPABILITY_WORDS.get(u, u) for u in decision.unmet)
        note += f"; {decision.resolved} lacks {lacking}"
    if decision.skipped:
        note += f"; {decision.describe_skipped()}"
    return f"[{note}]"


def answer_with(engines: EngineCache, decision, run):
    """Call ``run(engine, name)`` with the engine *decision* resolves to,
    falling back through the other capable candidates and then the model the
    request would otherwise use when one cannot be loaded or answered by.
    Another instance's copy that stops answering is dropped for this server's
    own. Returns ``(result, decision)``, the decision rewritten to name the
    model that answered."""
    names: list[str] = []
    if decision.routed:
        names = list(decision.candidates or (decision.resolved,))
    names.append(decision.current)
    from localm.inference.http_server import RouteRefused as _RouteRefused
    errors: list[str] = []
    skipped = []
    refused = None
    for name in names:
        if name == decision.current and refused is not None:
            decision = decision.asked(refused.model, refused.fit, errors)
        try:
            # A load prints native sizing diagnostics straight to stdout, the
            # stream the JSON-RPC frames travel on.
            with _quiet_stdout():
                engine = engines.get_loaded_chat(
                    name, skip_if_latched=name != decision.current,
                    routed=name != decision.current,
                    named=name == decision.current and decision.pinned)
            try:
                result = run(engine, name)
            except ModelEvictedError:
                with _quiet_stdout():
                    engine = engines.get_loaded_chat(name)
                result = run(engine, name)
            except RuntimeError as e:
                if not engines.is_peer(engine):
                    raise
                engines.drop_peer(name)
                _srv._log(f"the instance answering {name} failed ({e}); loading it here")
                with _quiet_stdout():
                    engine = engines.get_loaded(name)
                result = run(engine, name)
        except ModelLoadSkipped as e:
            skipped.append(e.skipped)
            _srv._log(f"not loading {name}: {e}")
            continue
        except _RouteRefused as e:
            refused = refused or e
            _srv._log(f"not loading {name}: {e.reason}")
            continue
        except Exception as e:
            if name == decision.current and decision.suggested and not decision.pinned:
                raise RuntimeError(f"{e} [{decision.describe()}]") from e
            if name == decision.current:
                raise
            errors.append(f"{name}: {e}")
            _srv._log(f"warning: could not answer with {name}: {e}")
            continue
        if skipped:
            decision = decision.with_skipped(skipped)
        if name == decision.resolved:
            return result, decision
        if name == decision.current:
            return result, decision.without_route(errors)
        return result, decision.answered_by(name)
    raise RuntimeError("no model could answer: " + "; ".join(errors))


_CONFIGURED_EMBEDDER = "configured"
_NO_EMBEDDER = "No embedding model is installed. Call setup_embeddings first."


def _named_embedding_path(model: Optional[str]) -> Optional[str]:
    """How to embed when *model* names a registered embedding GGUF or the
    configured ``embedding_model``, else None (no name, an unregistered or
    non-embedding name, or a model folder: all served by the engine path).
    Returns the GGUF file to embed with, or :data:`_CONFIGURED_EMBEDDER` when
    the configured embedder serves it. Raises ``reranker.RerankerModelError``
    for a reranker or a broken entry. Blocking."""
    name = (model or "").strip()
    if not name:
        return None
    from localm.config import load_config, load_registry
    from localm.inference import reranker
    from localm.model_manager.registry import _entry_path, entry_is_reranker
    entry = load_registry().get(name)
    configured = str(load_config().get("embedding_model") or "").strip()
    if name == configured:
        return _CONFIGURED_EMBEDDER
    if not isinstance(entry, dict) or entry.get("model_type") != "embedding":
        return None
    if entry_is_reranker(name, entry):
        raise reranker.RerankerModelError(
            f"Model {name!r} is a reranker, not an embedding model: it scores "
            "query and document pairs (use the rerank tool).", 422)
    raw = _entry_path(entry)
    if raw and Path(raw).is_dir():
        return None
    return reranker.named_embedding_path(name, entry) or _CONFIGURED_EMBEDDER


def build(engines: EngineCache) -> dict[str, dict]:
    """``chat`` and ``embed``, both served from *engines*, and ``rerank``,
    served by the reranker model."""
    def chat(args: dict) -> dict:
        prompt = args.get("prompt", "")
        if not prompt:
            return _text_result("'prompt' is required", is_error=True)
        images = args.get("images") or []
        if isinstance(images, str):
            images = [images]
        try:
            parts = [_image_part(ref) for ref in images]
        except ValueError as e:
            return _text_result(str(e), is_error=True)
        messages = []
        if args.get("system"):
            messages.append({"role": "system", "content": args["system"]})
        if parts:
            messages.append({"role": "user",
                             "content": parts + [{"type": "text", "text": prompt}]})
        else:
            messages.append({"role": "user", "content": prompt})
        gen: dict = {}
        for key in ("max_tokens", "temperature", "seed"):
            if args.get(key) is not None:
                gen[key] = args[key]
        # A model the client named is always used; otherwise a request the
        # default model cannot serve is answered by an installed model that
        # can.
        decision = engines.route(args.get("model"), messages)

        def _run(engine, _name):
            pieces: list[str] = []
            cut: list[str] = []

            def _on_status(status: str) -> None:
                if pieces and status_code_of(status) == "window_short":
                    cut.append(CUT_SHORT_NOTE)
                _srv.report_progress(status)

            with engines.serving(engine):
                for piece in engine.chat_stream(messages, on_status=_on_status, **gen):
                    pieces.append(piece)
                if getattr(engine, "last_repeating", False) is True:
                    cut[:0] = [f"({REPEATED_NOTE})"]
            return "".join(pieces), cut[:1]

        (text, notes), decision = answer_with(engines, decision, _run)
        result = _text_result(text)
        result["content"].extend({"type": "text", "text": note} for note in notes)
        note = routing_note(decision)
        if note:
            result["content"].append({"type": "text", "text": note})
        return result

    def embed(args: dict) -> dict:
        texts = args.get("texts")
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return _text_result("'texts' is required (string or list)", is_error=True)
        from localm.inference import reranker
        from localm.inference.backends.base import PretokenizerUnsafeInputError
        try:
            with _quiet_stdout():
                named_path = _named_embedding_path(args.get("model"))
                if named_path is None and not (args.get("model") or "").strip():
                    try:
                        engines.resolve_model(None)
                    except ValueError:
                        # No chat model to ask: the configured embedder answers.
                        named_path = _CONFIGURED_EMBEDDER
        except reranker.RerankerModelError as e:
            return _text_result(str(e), is_error=True)
        if named_path is not None:
            try:
                with _quiet_stdout():
                    if named_path == _CONFIGURED_EMBEDDER:
                        from localm.inference.embedder import embed_texts, last_error
                        vecs = embed_texts(list(texts))
                        if vecs is None:
                            return _text_result(
                                f"Embedding model unavailable ({last_error() or 'not installed'}). "
                                "Call setup_embeddings first.", is_error=True)
                    else:
                        vecs = reranker.embed(named_path, texts)
            except (reranker.RerankerUnavailableError, PretokenizerUnsafeInputError,
                    RuntimeError) as e:
                return _text_result(f"Embedding failed: {e}", is_error=True)
            return _text_result(json.dumps(vecs))

        def _embed_once():
            # A fresh embedder load can print to stdout too, like chat() above.
            with _quiet_stdout():
                engine = engines.get(args.get("model"))
                if (getattr(engine, "loaded", True) is not True
                        and getattr(getattr(engine, "_backend", None), "can_embed",
                                    True) is not False):
                    # Admission and the load under one GPU load lease hold.
                    engine = engines.get_loaded(engines.resolve_model(args.get("model")))
            with engines.serving(engine):
                return engine.embed(texts)

        try:
            try:
                vecs = _embed_once()
            except ModelEvictedError:
                # Evicted between the fetch and the pin: fetched once more.
                vecs = _embed_once()
        except NotImplementedError as e:
            text = _NO_EMBEDDER if "setup-embeddings" in str(e) else str(e)
            return _text_result(text, is_error=True)
        return _text_result(json.dumps(vecs))

    def rerank(args: dict) -> dict:
        from localm.inference import reranker
        from localm.inference.backends.base import (
            PretokenizerUnsafeInputError, RerankerHeadMissingError,
            RerankInputError)
        query = args.get("query")
        documents = args.get("documents")
        if isinstance(documents, str):
            documents = [documents]
        if not isinstance(query, str) or not query.strip():
            return _text_result("'query' is required", is_error=True)
        if (not isinstance(documents, list) or not documents
                or not all(isinstance(d, str) for d in documents)):
            return _text_result(
                "'documents' is required (a list of strings)", is_error=True)
        top_n = args.get("top_n")
        if top_n is not None and (
                isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1):
            return _text_result("'top_n' must be a positive integer", is_error=True)
        # A fresh reranker load can print to stdout too, like chat() above.
        try:
            with _quiet_stdout():
                name, path = reranker.resolve_reranker(args.get("model"))
                outcome = reranker.rerank(path, query, documents)
        except (reranker.RerankerModelError, RerankInputError,
                PretokenizerUnsafeInputError, RerankerHeadMissingError,
                RuntimeError) as e:
            return _text_result(str(e), is_error=True)
        results = reranker.rank_results(outcome.scored, top_n, outcome.labels)
        return _text_result(json.dumps({"model": name, "results": results}))

    return {
        "chat": {
            "description": (
                "Generate a response with a local LLM (fully offline). Without "
                "'model', a request the default model cannot serve (attached "
                "images it cannot read, a longer conversation than it was "
                "trained for) is answered by an installed model that can, and "
                "the reply ends with a note naming it; a named 'model' always "
                "answers."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt":      {"type": "string", "description": "User prompt"},
                    "system":      {"type": "string", "description": "Optional system prompt"},
                    "images":      {"type": "array", "items": {"type": "string"},
                                    "description": "Images for the model to read: local "
                                                   "image file paths or data:image/... "
                                                   "URIs"},
                    "model":       MODEL_PARAM,
                    "max_tokens":  {"type": "integer", "description": "Max tokens to generate"},
                    "temperature": {"type": "number", "description": "Sampling temperature"},
                    "seed":        {"type": "integer", "description": "Sampling seed"},
                },
                "required": ["prompt"],
            },
            "handler": chat,
        },
        "embed": {
            "description": "Compute embedding vectors for one or more texts with a local model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "texts": {"type": "array", "description": "Texts to embed",
                              "items": {"type": "string"}},
                    "model": MODEL_PARAM,
                },
                "required": ["texts"],
            },
            "handler": embed,
        },
        "rerank": {
            "description": (
                "Rank documents by relevance to a query with a local reranker "
                "model. Returns each document's index and relevance_score, best "
                "first; a higher score is more relevant."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The query"},
                    "documents": {"type": "array", "description": "Documents to rank",
                                  "items": {"type": "string"}},
                    "top_n": {"type": "integer",
                              "description": "Return only the best N documents"},
                    "model": {"type": "string",
                              "description": "Registered reranker model name "
                                             "(default: the only registered reranker)"},
                },
                "required": ["query", "documents"],
            },
            "handler": rerank,
        },
    }
