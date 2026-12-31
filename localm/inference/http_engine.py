# SPDX-License-Identifier: AGPL-3.0-or-later
"""An Engine-compatible client that talks to a running localm server's ``/v1`` API.

The thin-client piece: ``localm run`` ATTACHES to the per-directory server (chat
flows through its OpenAI-compatible ``/v1/chat/completions``) instead of loading
a SECOND copy of the model in-process - the same attach-or-spawn model the GUI
uses. It is duck-typed to :class:`localm.inference.engine.Engine`, implementing
ONLY the surface the chat REPL touches:

    chat_stream(messages, **gen_opts) -> Iterator[str]
    count_tokens(text) -> int
    display_name
    load() / unload()            (no-ops - the server owns the model + its VRAM)
    __enter__ / __exit__         (so ``with engine:`` works)
    loaded                       (always True for an attached server)

The CLI must NOT manage the remote server's model or VRAM (other clients share
it), so load/unload are no-ops.
"""

from __future__ import annotations

import json
from typing import Callable, Iterator, Optional

from localm import typedtext
from localm.inference.backends.base import (ContextCapacityExceededError,
                                            UnsupportedInputError, stall_limits_apply)
from localm.inference.protocol import StatusText, repeating_in

_CHAT_TIMEOUT_S = 300


def _error_detail(resp) -> str:
    """A short human message from an error response (FastAPI's ``{"detail": ...}``
    when present, else the raw body)."""
    try:
        body = resp.json()
        if isinstance(body, dict) and "detail" in body:
            d = body["detail"]
            return d if isinstance(d, str) else str(d)
    except Exception:
        pass
    text = getattr(resp, "text", "") or f"HTTP {getattr(resp, 'status_code', '?')}"
    return text[:400]


def _routing_object(raw) -> Optional[dict]:
    """The JSON object in an ``X-Localm-Model-Routing`` header value, or None
    when it is absent or not a JSON object."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


class PeerContextCapacityError(ContextCapacityExceededError, RuntimeError):
    """The other server answered that the conversation does not fit its
    model's context (HTTP 413)."""


class HttpEngine:
    """Engine stand-in that routes chat through a remote localm server's ``/v1`` API."""

    # Sent as X-Client-Id and X-Localm-Session-Mode when set: the surface this
    # engine serves and its resolved session mode, which a localm server records
    # the exchange no less privately than.
    _client_id: Optional[str] = None
    _session_mode: Optional[str] = None

    def __init__(self, base_url: str, *, token: Optional[str] = None,
                 model: Optional[str] = None, display_name: Optional[str] = None,
                 pin_model: bool = True, client_id: Optional[str] = None,
                 session_mode: Optional[str] = None):
        self._base = base_url.rstrip("/")
        self._token = token
        self._client_id = client_id
        self._session_mode = session_mode
        self._model = model
        self.display_name = display_name or model or "remote model"
        # False: *model* is only the preferred model, and the server answers a
        # request it cannot serve with an installed model that can.
        self.pin_model = bool(pin_model)
        # The model the server reported answering the most recent request.
        self.answered_model: Optional[str] = None
        # The capability-routing object of the most recent request's refusal.
        self.refusal_routing: Optional[dict] = None
        self.sampler_report: Optional[dict] = None
        # True when the server ended the most recent reply because it only repeated itself.
        self.last_repeating = False

    # --- lifecycle (no-ops: the server owns the model) ---------------------- #
    @property
    def loaded(self) -> bool:
        return True

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def __enter__(self) -> HttpEngine:
        return self

    def __exit__(self, *_exc) -> None:
        pass

    # --- token estimate ----------------------------------------------------- #
    def count_tokens(self, text: str) -> int:
        """Estimate token count. There is no remote tokenizer; the REPL uses this
        only for a tok/s readout and the compaction trigger, where a chars-over-4
        estimate is adequate (the in-process Engine uses the same fallback when its
        model is not loaded)."""
        return max(1, len(text or "") // 4)

    def context_capacity(self, refresh: bool = False) -> Optional[int]:
        """The loaded model's context ceiling from the server's /v1/config
        (``effective_ctx_max``), read on every call, since the server's ceiling
        follows the memory available; with *refresh*, the server recomputes it
        from the memory available now first (``?refresh=1``). A failed read
        returns the last ceiling read, or None when none was. Best-effort:
        never raises."""
        try:
            import requests

            from localm.loopback_http import direct
            resp = requests.get(f"{self._base}/config" + ("?refresh=1" if refresh else ""),
                                headers=self._headers(), timeout=15,
                                allow_redirects=False, **direct(self._base))
            if resp.status_code == 200:
                v = resp.json().get("effective_ctx_max")
                if isinstance(v, int) and v > 0:
                    self._ctx_capacity = v
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("http engine: /config not read (%s)", type(exc).__name__)
        return getattr(self, "_ctx_capacity", None)

    def refresh_context_capacity(self) -> Optional[int]:
        """:meth:`context_capacity` after the server recomputed its context
        ceiling from the memory available now (``/v1/config?refresh=1``)."""
        return self.context_capacity(refresh=True)

    # --- chat --------------------------------------------------------------- #
    def _headers(self) -> dict:
        """Request headers. Inside :func:`no_stall_limits` the request names
        itself a coder request (``X-Client-Id: coder``), which an owner
        credential's server runs with no stall limits."""
        h = {"Content-Type": "application/json"}
        if self._token:
            from localm.model_source_credentials import header_key
            h["Authorization"] = f"Bearer {header_key(self._token)}"
        client_id = self._client_id if stall_limits_apply() else "coder"
        if client_id or self._session_mode:
            from localm.audit import CLIENT_ID_HEADER, SESSION_MODE_HEADER
            if client_id:
                h[CLIENT_ID_HEADER] = client_id
            if self._session_mode:
                h[SESSION_MODE_HEADER] = str(
                    getattr(self._session_mode, "value", self._session_mode))
        return h

    def _chat_timeout(self):
        """The ``requests`` timeout of a chat: 300 s (connect, and each read),
        or ``(300, None)``, no read limit, inside :func:`no_stall_limits` for a
        server on this machine (a loopback address)."""
        if stall_limits_apply():
            return _CHAT_TIMEOUT_S
        from urllib.parse import urlsplit

        from localm.bindhost import is_loopback_host
        if is_loopback_host(urlsplit(self._base).hostname or ""):
            return (_CHAT_TIMEOUT_S, None)
        return _CHAT_TIMEOUT_S

    @typedtext.remembering_chat
    def chat_stream(self, messages: list[dict], *,
                    max_tokens: Optional[int] = None,
                    temperature: Optional[float] = None,
                    top_p: Optional[float] = None,
                    top_k: Optional[int] = None,
                    repeat_penalty: Optional[float] = None,
                    grammar: Optional[str] = None,
                    seed: Optional[int] = None,
                    min_context: Optional[int] = None,
                    on_status: Optional[Callable[[str], None]] = None,
                    thinking: Optional[bool] = None,
                    cache_prompt: Optional[bool] = None,
                    model: Optional[str] = None,
                    min_p: Optional[float] = None,
                    samplers: Optional[dict] = None,
                    sampler_options: Optional[dict] = None) -> Iterator[str]:
        """Stream assistant tokens from the server's ``/v1/chat/completions``.
        *min_context* asks for a model whose trained window holds that many
        tokens; it only has an effect when ``pin_model`` is False. *model*
        names the model to answer this request instead of the engine's own,
        pinned.
        *thinking* True or False is sent as ``chat_template_kwargs.enable_thinking``.
        ``cache_prompt`` is sent when set. *samplers* maps fields of
        ``localm.inference.samplers.VALUES`` to values, sent as they are; what the
        server made of them (``{"used": [...], "skipped": {...}}``) is then in
        ``sampler_report``, None when it reported nothing. *sampler_options* is sent
        as it is (``protocol.SamplerOptions``). ``thinking_in_force`` is then "on", "off"
        or "auto", what the server says held for the reply, or None when it says nothing;
        ``last_finish_reason`` is why the reply ended, "stop" when the server did not say,
        and ``last_repeating`` True when it ended because it only repeated itself.

        Raises :class:`UnsupportedInputError` when the server refuses image input on
        a text-only model (so the REPL shows the same vision guidance as in-process),
        and ``RuntimeError`` for an unreachable server, a redirect (never followed),
        other error responses, or a
        stream that ends with ``finish_reason: "error"`` (its message is the last
        content piece, the server's error text). A refusal the server sends
        in-stream (``localm_error``, on a stream it opened before it finished
        preparing) raises exactly what the same HTTP error would. Before raising
        for a refusal, ``refusal_routing`` is set to the refusal's capability
        routing object (the ``X-Localm-Model-Routing`` header, or the in-stream
        ``localm_error["routing"]``) when it carries one; it is None otherwise."""
        import requests

        from localm.loopback_http import direct

        body: dict = {
            "model": model or self._model or self.display_name,
            "messages": messages,
            "stream": True,
        }
        # Only send params the caller set, so server defaults apply otherwise. top_k /
        # repeat_penalty / seed / grammar / cache_prompt are localm /v1 extensions; a
        # stricter server ignores unknown fields.
        for key, val in (("max_tokens", max_tokens), ("temperature", temperature),
                         ("top_p", top_p), ("top_k", top_k),
                         ("repeat_penalty", repeat_penalty), ("seed", seed),
                         ("grammar", grammar), ("cache_prompt", cache_prompt),
                         ("min_p", min_p), ("sampler_options", sampler_options)):
            if val is not None:
                body[key] = val
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        if not self.pin_model and not model:
            body["pin_model"] = False
            if min_context:
                body["min_context"] = int(min_context)
        body.update(samplers or {})
        self.answered_model = None
        self.refusal_routing = None
        self.sampler_report = None
        self.thinking_in_force: Optional[str] = None
        self.last_finish_reason = "stop"
        self.last_repeating = False

        try:
            headers = self._headers()
        except ValueError as e:
            raise RuntimeError(str(e)) from None
        try:
            resp = requests.post(f"{self._base}/chat/completions",
                                 json=body, headers=headers,
                                 stream=True, timeout=self._chat_timeout(),
                                 allow_redirects=False, **direct(self._base))
        except requests.RequestException as e:
            raise RuntimeError(
                f"Could not reach the localm server at {self._base}: {e}") from e

        if 300 <= resp.status_code < 400:
            resp.close()
            raise RuntimeError(
                f"The localm server at {self._base} answered with a redirect "
                f"(HTTP {resp.status_code}); localm does not follow it.")

        if resp.status_code >= 400:
            detail = _error_detail(resp)
            self.refusal_routing = _routing_object(
                (getattr(resp, "headers", None) or {}).get("X-Localm-Model-Routing"))
            # Mirror the in-process path: image-on-text-only is an UnsupportedInputError
            # the REPL catches to print vision guidance.
            if resp.status_code == 400 and "image" in detail.lower():
                raise UnsupportedInputError(detail)
            if resp.status_code == 413:
                raise PeerContextCapacityError(f"server error (HTTP 413): {detail}")
            raise RuntimeError(f"server error (HTTP {resp.status_code}): {detail}")

        from localm.inference.samplers import HEADER, report_from_header, report_in
        from localm.inference.saved_samplers import THINKING_HEADER
        self.sampler_report = report_from_header(
            (getattr(resp, "headers", None) or {}).get(HEADER))
        self.thinking_in_force = (getattr(resp, "headers", None) or {}).get(THINKING_HEADER)
        last_piece = ""
        thinking_open = False
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            line = raw.strip()
            if line.startswith("data:"):
                line = line[len("data:"):].strip()
            if not line or line == "[DONE]":
                continue
            try:
                chunk = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(chunk, dict):
                continue
            if isinstance(chunk.get("model"), str) and chunk["model"]:
                self.answered_model = chunk["model"]
            self.sampler_report = report_in(chunk) or self.sampler_report
            late = chunk.get("localm_headers")
            if isinstance(late, dict) and isinstance(late.get(THINKING_HEADER), str):
                self.thinking_in_force = late[THINKING_HEADER]
            choices = chunk.get("choices") or [{}]
            delta = (choices[0] or {}).get("delta") or {}
            refusal = chunk.get("localm_error")
            if isinstance(refusal, dict):
                code = refusal.get("status")
                detail = str(refusal.get("detail") or "request refused")
                routing = refusal.get("routing")
                self.refusal_routing = routing if isinstance(routing, dict) else None
                if code == 400 and "image" in detail.lower():
                    raise UnsupportedInputError(detail)
                if code == 413:
                    raise PeerContextCapacityError(f"server error (HTTP 413): {detail}")
                raise RuntimeError(f"server error (HTTP {code}): {detail}")
            self.last_finish_reason = (choices[0] or {}).get("finish_reason") or self.last_finish_reason
            self.last_repeating = self.last_repeating or repeating_in(chunk)
            if (choices[0] or {}).get("finish_reason") == "error":
                raise RuntimeError(
                    f"server error: {last_piece.strip() or 'generation failed'}")
            status = delta.get("status")
            if status and on_status:
                code, args = delta.get("status_code"), delta.get("status_args")
                if isinstance(code, str) and isinstance(args, dict):
                    status = StatusText(str(status), code, args)
                try:
                    on_status(status)
                except Exception:
                    from localm.debuglog import logger
                    logger.debug("chat_stream on_status callback raised (ignored)", exc_info=True)
            # The server already splits <think> reasoning out of `content` into its
            # own `reasoning_content` field. Re-wrap it in the same inline
            # <think>...</think> markers the in-process Engine's raw stream carries,
            # so cli/chat.py's ThinkSplitter/_ThinkPrinter dims it identically in
            # attach mode instead of silently dropping it.
            # No escaping needed: the server derives reasoning_content by
            # scanning for the FIRST "</think>" (ThinkSplitter in textnorm.py),
            # so a reasoning_content value can never itself contain an intact
            # "</think>" - reinjecting one here cannot confuse the client-side
            # splitter that re-parses this wrapped stream.
            # Reasoning behind answer text is one block that begins with a line break, so no
            # reader takes its tag for a word of the line (textnorm._Line.names_tag).
            reasoning = delta.get("reasoning_content")
            if reasoning and last_piece:
                yield reasoning if thinking_open else f"<think>\n{reasoning}"
                thinking_open = True
            elif reasoning:
                yield f"<think>{reasoning}</think>"
            piece = delta.get("content")
            if piece:
                last_piece = piece
                yield f"</think>{piece}" if thinking_open else piece
                thinking_open = False
        if thinking_open:
            yield "</think>"


def remote_model_status(base_url: str, token: Optional[str] = None,
                        *, timeout: float = 5.0) -> tuple[str, Optional[str]]:
    """Probe a server's loaded model via ``GET /v1/models``. Returns ``(state, id)``:

      - ``("loaded", "<id>")``  the server reports a model (its id).
      - ``("empty",  None)``    the server ANSWERED (200) but reports no model.
      - ``("unknown", None)``   we could not tell: unreachable, a redirect (never
        followed), an auth/scope error, or a malformed reply. This is NOT proof that no model is loaded - ``/v1/models``
        needs the ``models`` scope, so an attach token scoped only for chat gets a 403
        or a short answer (``limited``) here while chatting still works. Callers must
        not claim "no model loaded" on ``unknown``.

    Best-effort labelling only; never gates the attach."""
    import requests

    from localm.loopback_http import direct
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = requests.get(f"{base_url.rstrip('/')}/models",
                         headers=headers, timeout=timeout, allow_redirects=False,
                         **direct(base_url))
        if r.status_code >= 300:
            return "unknown", None
        body = r.json() or {}
        if body.get("limited"):
            return "unknown", None
        data = body.get("data") or []
        # /v1/models lists EVERY registered model (sorted), each with a `loaded`
        # flag and an `active` flag. Pick the active model (else the first loaded
        # one) - NOT data[0], which is the alphabetically-first REGISTERED model
        # and is almost never the loaded one, so reading it makes `localm run`
        # attach to, and force-load, the wrong model.
        # Entries whose id is not a non-empty string are skipped. See
        # test_remote_model_status_skips_an_entry_whose_id_is_not_a_string.
        dicts = [m for m in data
                 if isinstance(m, dict) and isinstance(m.get("id"), str) and m.get("id")]
        chosen = next((m for m in dicts if m.get("active")), None) \
            or next((m for m in dicts if m.get("loaded")), None)
        if chosen is None and dicts and not any(
                ("active" in m or "loaded" in m) for m in dicts):
            # An older / minimal server that sends no active/loaded markers at
            # all: fall back to the first entry (the pre-marker behaviour). When
            # markers ARE present we never fall back to data[0].
            chosen = dicts[0]
        if chosen is not None:
            return "loaded", chosen.get("id")
        return "empty", None
    except Exception:
        return "unknown", None


def remote_active_model(base_url: str, token: Optional[str] = None,
                        *, timeout: float = 5.0) -> Optional[str]:
    """The id of the server's active model, or None when unknown / none loaded.
    Thin wrapper over :func:`remote_model_status` for callers that only want the
    label. Prefer ``remote_model_status`` when you must distinguish "no model" from
    "could not read the model list" (see that function)."""
    return remote_model_status(base_url, token, timeout=timeout)[1]


def remote_model_identity(base_url: str, token: Optional[str], model_id: str,
                          *, timeout: float = 5.0) -> dict:
    """The file identity a server reports for *model_id* via
    ``GET /v1/models/{model_id}``: ``{"file", "size", "sha256"}``, where ``file``
    is the model file's base name. Each value is None when the server did not
    report it; all three are None when the request fails or is refused."""
    import requests
    from urllib.parse import quote

    from localm.loopback_http import direct
    ident: dict = {"file": None, "size": None, "sha256": None}
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = requests.get(f"{base_url.rstrip('/')}/models/{quote(model_id, safe='')}",
                         headers=headers, timeout=timeout, allow_redirects=False,
                         **direct(base_url))
        if r.status_code != 200:
            return ident
        body = r.json()
    except Exception:
        return ident
    if not isinstance(body, dict):
        return ident
    if isinstance(body.get("path"), str) and body["path"]:
        ident["file"] = body["path"]
    if isinstance(body.get("size_bytes"), int) and not isinstance(body["size_bytes"], bool):
        ident["size"] = body["size_bytes"]
    if isinstance(body.get("sha256"), str) and body["sha256"]:
        ident["sha256"] = body["sha256"].lower()
    return ident


def requested_model_identity(requested: str) -> Optional[dict]:
    """The local file identity of a model named on the command line: a registered
    name or a path on disk (registry.get_operator_model_info). Returns
    ``{"path", "size", "sha256"}`` (sha256 only for a registered name that records
    one), or None when *requested* resolves to no model file."""
    from pathlib import Path
    from localm.model_manager import load_registry
    from localm.model_manager.registry import get_operator_model_info
    try:
        reg = load_registry()
        info = get_operator_model_info(requested, reg=reg)
        if info is None or not info[0]:
            return None
        path = Path(info[0]).resolve()
        ident: dict = {"path": str(path), "size": None, "sha256": None}
        if path.is_file():
            ident["size"] = path.stat().st_size
    except (OSError, ValueError):
        return None
    entry = reg.get(requested)
    if isinstance(entry, dict) and isinstance(entry.get("sha256"), str) and entry["sha256"]:
        ident["sha256"] = entry["sha256"].lower()
    return ident


def served_model_is_requested(base_url: str, token: Optional[str], active: str,
                              requested: str) -> bool:
    """True when the server's *active* model is the model *requested* on the
    command line, by name or by file.

    Same name, or two registered names for one file (names_same_model), is True
    without a request. Otherwise the requested name or path is resolved locally
    (requested_model_identity), the server's identity for *active* is read
    (remote_model_identity) and the two are compared with
    peer_routing._same_file: same path or sha256, or the same base name and byte
    size. False when they differ, when *requested* resolves to no model file, or
    when the server's identity cannot be read."""
    from localm.model_manager import names_same_model
    if not active or not requested:
        return False
    if names_same_model(active, requested):
        return True
    mine = requested_model_identity(requested)
    if mine is None:
        return False
    theirs = remote_model_identity(base_url, token, active)
    from localm.peer_routing import _same_file
    return _same_file(mine, theirs) is True
