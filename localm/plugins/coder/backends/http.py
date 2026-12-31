# SPDX-License-Identifier: AGPL-3.0-or-later
"""
HTTP backend - connects to any OpenAI-compatible inference endpoint.

Covers:
  - localm serve (offline, local model)
  - OpenAI API          (online, requires OPENAI_API_KEY)
  - Anthropic Messages  (online, requires ANTHROPIC_API_KEY) via openai-compat shim
  - Ollama              (offline, localhost:11434)
  - LM Studio, llama.cpp server, etc.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional
from urllib.parse import quote, urlencode

import requests

from localm import typedtext
from localm.loopback_http import direct

from .. import model_catalog, providers
from . import anthropic_api, openai_responses
from .base import BaseLLMBackend
from .provider_reply import ProviderError, ProviderReply
from .record import ProviderRecord

# Tokens of reply added to a side call's own limit, for the model's reasoning.
_THINKING_ROOM = 25_000

# The most pages of a provider's model list that are read.
_MODEL_LIST_PAGES = 20

# Retry policy for rate limits and transient server errors (mainly relevant
# for the opt-in cloud providers; a local server never returns 429).
_RETRY_STATUSES = {429, 500, 502, 503, 529}
_MAX_RETRIES = 4
_BACKOFF_BASE_S = 2.0

# Seconds an explicit ``--url`` server has in all to answer the identity probe,
# and the most bytes of its answer that are read.
_IDENTIFY_TIMEOUT_S = 5.0
_IDENTIFY_MAX_BYTES = 4096

# 503 from OUR OWN local server is never retried at all, unlike 429/500/502/529,
# which keep the full budget above (a cloud provider's genuine
# rate-limit/overload signal). Every 503 reachable from this backend's own call
# path (/v1/chat/completions, /v1/completions, both resolving their engine via
# inference/http_server.py's get_engine(), which always calls
# switch_engine(..., preempt=False)) is either deterministic or has already
# exhausted its own resolution window server-side:
#   - "Model load was superseded by a newer request" is UNREACHABLE here:
#     superseding only cancels a preempt=True load (an explicit GUI/CLI model
#     switch), and a preempt=False load's cancel token is never wired to the
#     global one that .set() triggers.
#   - A VRAM-refusal 503 already waited on wait_for_vram_release() (vram.py, 5s
#     default) SERVER-SIDE before refusing.
#   - "No model loaded"/"No engine initialised" need an explicit user action
#     (load a model), not a passing few seconds.
#   - The grammar-check/embedding worker-fault 503 (inference/routes/chat.py) is
#     a deterministic isolated-worker crash that will almost certainly recur on
#     the identical retried request.
# A NON-local OpenAI-compatible endpoint (cloud or otherwise) is unaffected and
# keeps the existing behaviour.


class CoderAuthError(RuntimeError):
    """The inference server rejected the request for auth reasons (401/403).

    Carries an actionable hint (how to find/set the API key) instead of the bare
    '401 Client Error' that requests.raise_for_status would raise.
    """


class CoderServerError(RuntimeError):
    """A non-2xx response the server explained (a FastAPI ``{"detail": "..."}``
    body, or plain text), folded into the message - unlike
    ``resp.raise_for_status()``, which only reports the status line
    ("503 Server Error: Service Unavailable for url: ...") and never reads the
    body. ``status`` is the HTTP status of the response, or None when the
    error did not come from one."""

    def __init__(self, message: str = "", *, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class CoderServerLostError(CoderServerError, requests.exceptions.ConnectionError):
    """A connection that broke while the server was answering. It is both a
    CoderServerError (the coder prints it and exits) and a
    ``requests.ConnectionError``, so every caller that treats a dropped
    connection as "the server cannot be used" (a peer fallback, a cancelled
    run) still recognises it."""


def _response_detail(resp, hide_key: str = "") -> str:
    """Best-effort server-provided detail text from *resp*, or "" if none is
    extractable. Tries the FastAPI error shape (``{"detail": "..."}``) first,
    then falls back to the raw body text. Never raises: this runs on an
    already-failing response, and a parsing hiccup here must not replace a
    real error with a confusing one. Every copy of *hide_key* is replaced, then
    the text is bounded to 500 chars so a large or unexpected body cannot
    dominate the raised message."""
    try:
        data = resp.json()
    except Exception:
        data = None
    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, str) and detail.strip():
            return _without_key(detail.strip(), hide_key)[:500]
    try:
        text = resp.text
    except Exception:
        return ""
    if isinstance(text, str) and text.strip():
        return _without_key(text.strip(), hide_key)[:500]
    return ""


def _header(headers, name: str):
    """*headers*' value for *name*, or None when absent or unreadable."""
    getter = getattr(headers, "get", None)
    return getter(name) if callable(getter) else None


_LOCALM_KEY_ADVICE = (
    "This server requires an API key. Run `localm key show --reveal` to "
    "view the current key (or `localm key generate` to mint one), then "
    "pass it with `--api-key <key>` or set the LOCALM_API_KEY environment "
    "variable.")


def _without_key(text: str, key: str) -> str:
    """*text* with every copy of *key* replaced; *text* itself for a blank or
    placeholder key."""
    if not key or key == "localm":
        return text
    return text.replace(key, "<redacted>")


def _raise_for_status(resp, auth_advice: str = _LOCALM_KEY_ADVICE,
                      hide_key: str = "") -> None:
    """Turn a 401/403 into a CoderAuthError whose message ends with
    *auth_advice* (how to supply the key this server wants; localm's own key
    advice by default). Any other non-2xx response with server-provided detail
    (see _response_detail) raises CoderServerError with that detail folded in;
    otherwise falls back to plain resp.raise_for_status() (no detail was
    extractable, e.g. a non-JSON, non-text response)."""
    if resp.status_code in (401, 403):
        raise CoderAuthError(
            f"Authentication failed (HTTP {resp.status_code}) for {resp.url}. "
            f"{auth_advice}")
    if resp.status_code < 400:
        return
    detail = _response_detail(resp, hide_key)
    if detail:
        raise CoderServerError(
            f"HTTP {resp.status_code} error from {resp.url}: {detail}",
            status=resp.status_code)
    resp.raise_for_status()


def _retry_delay(response, attempt: int) -> float:
    """Honour Retry-After when present, else exponential backoff."""
    retry_after = response.headers.get("Retry-After", "")
    if retry_after.isdigit():
        return min(float(retry_after), 120.0)
    return min(_BACKOFF_BASE_S * (2 ** attempt), 60.0)


def _raise_on_redirect(resp: requests.Response, url: str) -> None:
    """Refuse a 3xx response outright: this backend never follows a redirect."""
    if 300 <= resp.status_code < 400:
        from localm.credential_redirects import never_follows_message
        loc = resp.headers.get("Location", "?")
        resp.close()
        raise CoderServerError(
            f"HTTP {resp.status_code} redirect from {url} refused: "
            + never_follows_message(loc))


_LOST_SERVER_ERRORS = (requests.exceptions.ChunkedEncodingError,
                       requests.exceptions.ConnectionError,
                       requests.exceptions.Timeout)

# Seconds a lost server's registry entry is given to disappear before the
# stop is judged not recorded (a graceful stop removes its entry as it exits).
_STOP_RECORD_GRACE_S = 3.0

# Registry entry id of the localm server answering on a port, by port, noted
# before the first request to it so a later loss can be compared with it.
_SERVER_ENTRY_IDS: dict[int, str] = {}


def _url_port(url: str) -> Optional[int]:
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url)
        return parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return None


def _note_server_entry(url: str) -> None:
    """Remember which registry entry belongs to the loopback server at *url*,
    once per port, so :func:`_stop_was_recorded` can tell a stop from a loss."""
    port = _url_port(url)
    if port is None or port in _SERVER_ENTRY_IDS:
        return
    try:
        from urllib.parse import urlsplit
        from localm.bindhost import is_loopback_host
        if not is_loopback_host(urlsplit(url).hostname or ""):
            return
        from localm import instances
        from localm.config import HOME_DIR
        for entry in instances.list_entries(HOME_DIR):
            if (entry.get("port") == port and entry.get("instance_id")
                    and instances.entry_process_state(entry)[0]
                    in ("same", "unknown")):
                _SERVER_ENTRY_IDS[port] = str(entry["instance_id"])
                return
    except Exception as e:                                     # noqa: BLE001
        from localm.debuglog import logger
        logger.debug("coder: registry entry of %s not read: %r", url, e)


def _stop_was_recorded(url: str) -> bool:
    """True when the registry entry noted for the server at *url* is gone: a
    graceful stop removes it as the server exits. A server whose entry stays
    (killed, crashed) or was never seen is not reported as stopped."""
    port = _url_port(url)
    instance_id = _SERVER_ENTRY_IDS.get(port) if port is not None else None
    if not instance_id:
        return False
    try:
        from localm import instances
        from localm.config import HOME_DIR
        path = instances.registry_path(HOME_DIR, instance_id)
        deadline = time.monotonic() + _STOP_RECORD_GRACE_S
        while path.exists():
            entry = instances.read_entry(path)
            if entry is None:
                return True
            if (instances.entry_process_state(entry)[0] == "gone"
                    or time.monotonic() >= deadline):
                return False
            time.sleep(0.1)
        return True
    except Exception as e:                                     # noqa: BLE001
        from localm.debuglog import logger
        logger.debug("coder: stop record of %s not read: %r", url, e)
        return False


def _is_connect_failure(exc: BaseException) -> bool:
    """True when *exc* says no connection was ever made (refused, unresolvable
    host, connect timeout), found anywhere in its cause chain."""
    from urllib3.exceptions import ConnectTimeoutError, NewConnectionError
    seen: set[int] = set()
    todo: list = [exc]
    while todo and len(seen) < 16:
        cur = todo.pop()
        if id(cur) in seen or not isinstance(cur, BaseException):
            continue
        seen.add(id(cur))
        if isinstance(cur, (requests.exceptions.ConnectTimeout,
                            ConnectTimeoutError, NewConnectionError)):
            return True
        todo.extend(cur.args)
        todo.extend([cur.__cause__, cur.__context__,
                     getattr(cur, "reason", None)])
    return False


def _lost_server_error(exc: BaseException, url: str, *,
                       mid_reply: bool) -> Optional[CoderServerLostError]:
    """The CoderServerLostError for a connection that broke while *url* was
    answering, or None when *exc* is not such a break (a connection that was
    never made keeps its own error unless the reply had already started)."""
    if not isinstance(exc, _LOST_SERVER_ERRORS):
        return None
    if not mid_reply and _is_connect_failure(exc):
        return None
    port = _url_port(url)
    where = f"{url} (port {port})" if port is not None else url
    what = "was stopped" if _stop_was_recorded(url) else "stopped answering"
    return CoderServerLostError(
        f"The model server at {where} {what} while the coder was waiting for "
        "its reply. Start the server again, then run `localm coder --resume` "
        "to continue this session.")


# Seconds between two checks for Ctrl+C while the main thread waits on the
# network (see _interruptible_call).
_INTERRUPT_SLICE_S = 0.5


_recording = threading.local()
_recorder_lock = threading.Lock()
_recorder_installed = False


def _install_socket_recorder() -> None:
    """Wrap urllib3's ``HTTPConnection._new_conn`` (HTTPS connections use it
    too) so a socket opened on a thread whose ``_recording.sockets`` is a list
    is appended to it. No effect on a thread without that list. Idempotent."""
    global _recorder_installed
    with _recorder_lock:
        if _recorder_installed:
            return
        from urllib3.connection import HTTPConnection
        original = HTTPConnection._new_conn

        def _new_conn(self):
            sock = original(self)
            sockets = getattr(_recording, "sockets", None)
            if sockets is not None:
                sockets.append(sock)
            return sock

        HTTPConnection._new_conn = _new_conn  # type: ignore[method-assign]
        _recorder_installed = True


def _cut(sockets: list) -> None:
    """Shut down every socket in *sockets*: the worker's read ends and the
    server sees the client leave."""
    import socket
    for sock in sockets:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError as e:
            from localm.debuglog import logger
            logger.debug("coder: shutting down a left call's socket failed: %r", e)


def _cut_when_closed(resp: Any, sockets: list) -> None:
    """Have *resp*, the reply that came over *sockets*, shut down its connection when it is closed
    before its end (the TLS socket with https), and close it on another thread: closing waits
    for a thread that reads it, for as long as the server is silent."""
    close = resp.close

    def cut_and_close() -> None:
        vars(resp).pop("close", None)       # ends the circle that keeps the reply in memory
        if getattr(resp, "_content_consumed", True):
            close()
            return
        own = getattr(getattr(getattr(resp, "raw", None), "_sock_shutdown", None), "__self__", None)
        _cut(sockets if own is None else [own])
        threading.Thread(target=close, name="coder-http-close", daemon=True).start()
    resp.close = cut_and_close


def _interruptible_call(fn: Callable[[], Any]) -> Any:
    """``fn()``. On the main thread it runs on a worker thread while the main
    thread waits in ``_INTERRUPT_SLICE_S`` slices, so Ctrl+C (which Windows
    delivers only between such waits, never inside a blocking socket read)
    raises KeyboardInterrupt at once. When the wait is left that way, the
    sockets the call opened are shut down, so the server stops the reply,
    and a response that still arrives is closed.
    Returns what *fn* returns, or raises what it raises."""
    if threading.current_thread() is not threading.main_thread():
        return fn()
    _install_socket_recorder()
    box: dict = {}
    sockets: list = []
    done = threading.Event()
    lock = threading.Lock()

    def run() -> None:
        _recording.sockets = sockets
        try:
            value = fn()
            if hasattr(value, "close") and not getattr(value, "_content_consumed", True):
                _cut_when_closed(value, sockets)
            with lock:
                box["value"] = value
                left = box.get("left", False)
            if left and hasattr(value, "close"):
                value.close()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
        finally:
            _recording.sockets = None
            done.set()

    threading.Thread(target=run, name="coder-http-call", daemon=True).start()
    try:
        while not done.wait(_INTERRUPT_SLICE_S):
            pass
    except BaseException:
        with lock:
            box["left"] = True
            value = box.get("value")
        if value is not None and hasattr(value, "close"):
            value.close()
        _cut(sockets)
        raise
    if "error" in box:
        raise box["error"]
    return box["value"]


def _interruptible_lines(resp, lines: Iterator) -> Iterator:
    """*lines* (read from *resp*), read on a worker thread and handed over
    through a queue that the main thread waits on in ``_INTERRUPT_SLICE_S``
    slices, so Ctrl+C ends the wait at once. An exception the reader raises is
    raised here. When the consumer stops early (Ctrl+C, close), *resp* is
    closed, which ends the reader and tells the server the reply is no longer
    read."""
    import queue

    items: queue.SimpleQueue = queue.SimpleQueue()

    def pump() -> None:
        try:
            for line in lines:
                items.put(("line", line))
            items.put(("end", None))
        except BaseException as exc:  # noqa: BLE001
            items.put(("error", exc))

    threading.Thread(target=pump, name="coder-http-lines", daemon=True).start()
    finished = False
    try:
        while True:
            try:
                kind, value = items.get(timeout=_INTERRUPT_SLICE_S)
            except queue.Empty:
                continue
            if kind == "end":
                finished = True
                return
            if kind == "error":
                finished = True
                raise value
            yield value
    finally:
        if not finished:
            resp.close()


def _guarded_lines(resp, url: str) -> Iterator:
    """``resp.iter_lines()`` where a connection that breaks mid-reply raises
    the CoderServerError of :func:`_lost_server_error`. On the main thread the
    lines are read through :func:`_interruptible_lines`."""
    lines = iter(resp.iter_lines())
    if threading.current_thread() is threading.main_thread():
        lines = _interruptible_lines(resp, lines)
    while True:
        try:
            line = next(lines)
        except StopIteration:
            return
        except _LOST_SERVER_ERRORS as exc:
            mapped = _lost_server_error(exc, url, mid_reply=True)
            if mapped is None:
                raise
            raise mapped from exc
        yield line


def _reply_lines(resp, url: str) -> Iterator[str]:
    """The lines of the reply *resp* that are not blank, as text. A reply that is one JSON
    object over several lines, and no event stream, comes as one line when it has ended."""
    whole: list[str] = []
    first = True
    for line in _guarded_lines(resp, url):
        text = (line.decode() if isinstance(line, bytes) else line).strip()
        if whole or first and text.startswith("{") and not _is_json(text):
            whole.append(text)
        elif text:
            yield text
        first = first and not text
    if whole:
        yield "\n".join(whole)


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _post_with_retry(url: str, *, headers: dict, json_body: dict,
                     timeout: float | tuple[float, Optional[float]],
                     stream: bool = False,
                     verify: bool | str = True, retry_503: bool = True,
                     pinned: bool = False) -> requests.Response:
    """POST with retry on 429/5xx. Returns the first non-retryable response.

    retry_503=False (passed by HTTPBackend for its own local server - see the
    comment above _RETRY_STATUSES for why) makes a 503 immediately
    non-retryable, same as any status outside _RETRY_STATUSES; every other
    retryable status keeps the full _MAX_RETRIES budget unchanged.

    Never follows a redirect (allow_redirects=False, every 3xx raises via
    _raise_on_redirect). pinned=True routes the request through
    netpolicy.pinned_request, which resolves and validates the host's IP
    itself and pins the socket to it - see HTTPBackend.__init__."""
    last = None
    _note_server_entry(url)
    for attempt in range(_MAX_RETRIES + 1):
        try:
            if pinned:
                from localm import netpolicy
                resp = _interruptible_call(lambda: netpolicy.pinned_request(
                    "POST", url, headers=headers, json=json_body,
                    timeout=timeout, stream=stream, verify=verify,
                    allow_redirects=False))
            else:
                resp = _interruptible_call(lambda: requests.post(
                    url, headers=headers, json=json_body, timeout=timeout,
                    stream=stream, verify=verify, allow_redirects=False,
                    **direct(url)))
        except _LOST_SERVER_ERRORS as exc:
            mapped = _lost_server_error(exc, url, mid_reply=False)
            if mapped is None:
                raise
            raise mapped from exc
        _raise_on_redirect(resp, url)
        if resp.status_code not in _RETRY_STATUSES or attempt == _MAX_RETRIES:
            return resp
        if resp.status_code == 503 and not retry_503:
            return resp
        delay = _retry_delay(resp, attempt)
        resp.close()
        last = resp
        time.sleep(delay)
    return last  # unreachable, keeps type checkers happy


# The "path" argument of a call whose argument JSON was cut off.
_CUT_PATH_RE = re.compile(r'"path"\s*:\s*("(?:[^"\\\n]|\\.){0,1000}")\s*[,}]')


def _unfinished_native_call(name: str, raw: str) -> str:
    """A call to *name* that reads as left unfinished, holding the ``path`` of
    the cut argument text *raw* when that path arrived whole, and nothing else
    of it."""
    from localm.inference.tool_formats import JSON
    found = _CUT_PATH_RE.search(raw)
    args: dict = {}
    if found:
        try:
            args = {"path": json.loads(found.group(1))}
        except (ValueError, RecursionError):
            args = {}
    whole = JSON.render_call(name, args)
    return whole[:whole.rindex("}}")] + (", " if args else "")


def _incomplete_reply(url: str) -> CoderServerError:
    """The error for a reply stream that ended with neither a finish reason nor
    an end-of-stream marker."""
    return CoderServerError(
        f"The reply from {url} ended before it was finished, so nothing in it "
        "was run. Send the task again.")


def _anthropic_finish(stop_reason: Any) -> str:
    """An Anthropic ``stop_reason`` as an OpenAI ``finish_reason``: "length"
    for ``max_tokens``, the reason as it is otherwise, "" for none."""
    if not isinstance(stop_reason, str):
        return ""
    return "length" if stop_reason == "max_tokens" else stop_reason


def _markers_of(value: Any) -> tuple:
    """``(openers, closers)`` from a ``tool_call_markers`` value of
    ``/v1/config``; ``((), ())`` for anything but that shape."""
    if not isinstance(value, dict):
        return (), ()

    def texts(key: str) -> tuple:
        got = value.get(key)
        if not isinstance(got, list):
            return ()
        return tuple(t for t in got if isinstance(t, str) and t)

    return texts("openers"), texts("closers")


class _PerThread:
    """An attribute whose value is kept per thread: a thread that never set it
    reads *default* (a fresh copy when it is a dict), whatever other threads
    set. Holds the state of the request a thread made last, so agents that
    share one backend on different threads never read each other's."""

    def __init__(self, default: Any) -> None:
        self._default = default

    def __set_name__(self, owner, name):
        self._slot = name

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None:
            return self
        local = obj.__dict__.get("_per_thread")
        if local is None or not hasattr(local, self._slot):
            default: Any = self._default
            return dict(default) if isinstance(default, dict) else default
        return getattr(local, self._slot)

    def __set__(self, obj: Any, value: Any) -> None:
        local = obj.__dict__.get("_per_thread")
        if local is None:
            local = obj.__dict__.setdefault("_per_thread", threading.local())
        setattr(local, self._slot, value)


class HTTPBackend(BaseLLMBackend):
    """
    OpenAI /v1/chat/completions compatible backend.

    Parameters
    ----------
    base_url:
        Root URL of the API, e.g. ``http://127.0.0.1:8080/v1``.
    model:
        Model identifier to pass in the request body.
    api_key:
        Bearer token (use ``"localm"`` or any placeholder for local servers), or
        a function returning it, called for every request.
    timeout:
        Per-request timeout in seconds.
    extra_params:
        Additional fields merged into every request body (e.g. ``top_k``).
    model_pinned:
        Whether *model* is a pin. False sends it to a localm server as the
        preferred model only, which the server may replace with an installed
        model that has what a request needs (see ``required_capabilities``).
        Ignored by any other server.
    required_capabilities:
        Capabilities the answering model must have, e.g. ``("tool_use",)``,
        sent to a localm server with every request. Ignored by any other
        server.
    gate_mode:
        The session's resolved mode, for the off-machine gate. None resolves
        the ambient coder mode.
    user_typed_remote:
        True when the user typed the flag naming this destination, which
        lets privacy mode proceed (the network policy still applies).
    trusted_peer:
        True for a peer localm the owner registered; skips the gate.

    A non-loopback *base_url* is checked by ``remotegate`` and the network
    policy before the backend exists; a refusal raises.

    Every request to a localm server carries ``context_reserve``
    (``AGENT_CONTEXT_RESERVE``), the context window an agent session needs;
    a model's next load is planned for it, and a loaded model grows its context
    in place.
    """

    # Tokens of context window an agent session asks a localm server for.
    AGENT_CONTEXT_RESERVE = 32768

    # Anthropic requires max_tokens on every request; OpenAI-compat does not.
    _ANTHROPIC_DEFAULT_MAX_TOKENS = 4096

    # The coder session's resolved session mode ("privacy" | "log" | "full"),
    # or None. When set, requests to a localm server carry it in
    # X-Localm-Session-Mode, and the server records them no less privately.
    session_mode: Optional[str] = None
    # False: a localm server is asked to load nothing for this backend's requests.
    loads_models: bool = True
    # Returns the name of the model a localm server has in use. Every request then names
    # that one (the backend's own model while it returns nothing) and carries
    # FOLLOW_MODEL_HEADER, so the server answers with the model in use.
    model_source: Optional[Callable[[], Optional[str]]] = None
    # The model the server is making the active one right now, or None. The agent waits
    # for that before a step (follow_loaded_model).
    model_changing: Optional[Callable[[], Optional[str]]] = None
    _ANTHROPIC_VERSION = "2023-06-01"

    @property
    def assume_ctx_window(self) -> bool:
        """True for a backend reached by an explicit ``--url`` to a server that
        is not localm: when that server reports no context window, the agent
        budgets against the configured ``n_ctx`` instead of not compacting
        ahead of the server's refusal. Setting it True marks the backend as
        reached by an explicit URL, which lets it ask once whether the server
        is a localm (see ``_identify_localm``): at once for a server on this
        machine, and for any other host at the first contact with it (a
        request, the window probe), after the off-machine warning and gate; a
        localm server reports its own window and compacts for itself, so this
        reads False for it."""
        return self._explicit_url and not self._is_local_server

    @assume_ctx_window.setter
    def assume_ctx_window(self, value: bool) -> None:
        self._explicit_url = bool(value)
        self._identify_armed = (
            self._explicit_url and not self._local_server
            and not self.anthropic and not self.native_tools)
        if self._identify_armed:
            from urllib.parse import urlsplit

            from localm.bindhost import is_loopback_host
            if is_loopback_host(urlsplit(self._base_url).hostname or ""):
                self.identify()

    _identify_armed = False
    # (model, tool_format_signals answer) the server gave for that model.
    _tool_format_kept: Optional[tuple] = None
    # (model, (openers, closers)) the server or the local registry gave for
    # that model, beside the tool format.
    _call_markers_kept: Optional[tuple] = None

    @property
    def _is_local_server(self) -> bool:
        """Whether this backend's server is a localm: built as one, or an
        explicit ``--url`` server that answered the identity probe as one. The
        probe is sent the first time this is read for an off-machine server;
        every read is a contact with the server."""
        if self._identify_armed:
            with self._identify_lock:
                if self._identify_armed:
                    self._identify_localm()
                    self._identify_armed = False
        return self._local_server

    @_is_local_server.setter
    def _is_local_server(self, value: bool) -> None:
        self._local_server = bool(value)
        self._identify_armed = False

    def _call_timeout(self):
        """The ``requests`` timeout of a model call (a chat, a stream, a model
        load): ``(connect, None)`` for a server on this machine (a loopback
        address), which is waited on however long its model takes to answer,
        and the constructor's ``timeout`` seconds (connect, and each read) for
        a server elsewhere."""
        from urllib.parse import urlsplit

        from localm.bindhost import is_loopback_host
        if is_loopback_host(urlsplit(self._base_url).hostname or ""):
            return (self._timeout, None)
        return self._timeout

    @property
    def supports_model_override(self) -> bool:
        """Whether a sub-agent may run on another model of this backend's
        server: only for a localm server speaking the OpenAI shape. Reading it
        may contact an explicit ``--url`` server once (the identity probe)."""
        return self._is_local_server and not self.anthropic

    def for_model(self, model: str) -> HTTPBackend:
        """A backend for *model* on this backend's own server: the same base
        URL, TLS setting, address pinning, credential, timeout, capability
        requirements and session mode; only the model differs. The credential
        is this backend's own value, so a backend with none (the ``"localm"``
        placeholder) hands none on. A localm server identified here stays
        identified, with no second probe. The destination already passed the
        off-machine gate when this backend was built."""
        child = HTTPBackend(
            self._base_url, model, api_key=self._api_key,
            timeout=self._timeout, native_tools=self.native_tools,
            anthropic=self.anthropic, localm_server=self._is_local_server,
            verify=self._verify, pinned=self._pinned,
            required_capabilities=self.required_capabilities,
            trusted_peer=True, **self._extra)
        child.session_mode = self.session_mode
        child.loads_models = self.loads_models
        return child

    @property
    def clamps_reply_limit(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        """True for a localm server, which fits a reply limit to the room its
        context window leaves."""
        return self._local_server

    @property
    def supports_grammar(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        """Whether requests carry the tool-call grammar: only for a localm
        server, and never for the Anthropic Messages shape. Reading it contacts
        nothing: an off-machine ``--url`` server reads False until its first
        contact identifies it."""
        return self._local_server and self._grammar

    @supports_grammar.setter
    def supports_grammar(self, value: bool) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
        self._grammar = bool(value)

    if TYPE_CHECKING:
        _last_usage: dict
        last_reply_compacted: bool
        last_window_short: bool
        _last_reasoning: str
        last_finish_reason: str
        last_grammar_dropped: bool
        last_repeating: bool
    else:
        _last_usage = _PerThread({})
        last_reply_compacted = _PerThread(False)
        last_window_short = _PerThread(False)
        _last_reasoning = _PerThread("")
        last_finish_reason = _PerThread("")
        last_grammar_dropped = _PerThread(False)
        last_repeating = _PerThread(False)

    @property
    def is_localm(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        """Whether the server is a localm that is spoken to in the OpenAI form."""
        return self._is_local_server and not self.anthropic

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | Callable[[], str] = "localm",
        timeout: int = 300,
        native_tools: bool = False,
        anthropic: bool = False,
        localm_server: bool = False,
        verify=None,
        pinned: bool = False,
        model_pinned: bool = True,
        required_capabilities=None,
        gate_mode: Optional[str] = None,
        user_typed_remote: bool = False,
        trusted_peer: bool = False,
        **extra_params,
    ) -> None:
        if not trusted_peer:
            from localm import remotegate
            remotegate.require_off_machine_allowed(
                base_url, session_mode=gate_mode, user_typed=user_typed_remote)
        self._base_url     = base_url.rstrip("/")
        self._model        = model
        self._api_key      = api_key
        # The key of the latest request, removed from text the server sends back.
        self._sent_key     = ""
        self._timeout      = timeout
        self._extra        = extra_params
        # Routes every request through netpolicy's IP-pinned transport instead
        # of a plain request. Requires check_url to have already validated
        # base_url - see builtin/coder/plug.py's HTTPBackend(..., pinned=...).
        self._pinned = bool(pinned)
        # This backend's OWN local server, as opposed to a cloud/remote
        # OpenAI-compatible endpoint - gates the 503 retry carve-out (see the
        # comment above _RETRY_STATUSES). Stored directly rather than reusing
        # supports_grammar below: that flag is ALSO False whenever anthropic
        # is set, which would wrongly re-enable full 503 retries for the
        # localm_server=True, anthropic=True combination.
        self._local_server = bool(localm_server)
        self._identify_armed = False
        self._identify_lock = threading.RLock()
        self._explicit_url = False
        self._replies = 0
        self.ctx_unknown_reason: Optional[str] = None
        # TLS verification for the POST. A localm network bind serves HTTPS via
        # its own local CA, so a loopback self-call must trust that CA; external
        # HTTPS (OpenAI/Anthropic) keeps normal public verification. verify=None
        # derives this from base_url; an explicit value overrides (tests).
        if verify is None:
            from localm import tls
            verify = tls.requests_verify(base_url)
        self._verify = verify
        self._last_usage = {}
        # True when the server compacted the conversation of the last request
        # to fit its context window (so last_usage counts the compacted prompt).
        self.last_reply_compacted = False
        # Most recent call's reasoning text (`reasoning_content`), the
        # non-streaming counterpart of chat_stream's on_reasoning callback - see
        # last_reasoning. Never mixed into chat()/chat_stream()'s returned or
        # yielded text.
        self._last_reasoning = ""
        self.native_tools  = native_tools
        # Anthropic speaks the Messages API (/v1/messages, x-api-key,
        # anthropic-version, content-block responses) - NOT the OpenAI
        # /chat/completions + Bearer shape. When True, chat()/chat_stream()
        # use the Messages translation below.
        self.anthropic     = anthropic
        self._tool_defs: list = []   # OpenAI-format tool definitions

        # GBNF grammar sampling is only supported by our own local server, so
        # only a backend EXPLICITLY constructed for one advertises it. A
        # blacklist approach would mislabel every third-party OpenAI-compatible
        # server (LM Studio, vLLM, a remote URL) as grammar-capable, and unknown
        # body fields can 400 there. A remote localm reached via a hand-typed
        # --backend URL loses grammar (conservative); the attach flow and
        # self-connections pass the flag.
        self._grammar = bool(localm_server) and not anthropic
        self._ctx_capacity_cached = False
        self._ctx_capacity: Optional[int] = None
        self.model_pinned = bool(model_pinned)
        self.required_capabilities = tuple(required_capabilities or ())
        # The model the server reported answering the most recent request, or
        # None before the first response.
        self.answered_model: Optional[str] = None
        # The server's note about a model it could not use for the most recent
        # request (see _note_routing), or None; on_routing_note, when set, is
        # called with each new note.
        self.routing_note: Optional[str] = None
        self.on_routing_note: Optional[Callable[[str], None]] = None

    def _identify_localm(self) -> None:
        """Ask the server at this backend's own address, once, whether it is a
        localm: ``GET <root>/whoami``, which every localm answers without a
        credential, so none is sent. An answer naming ``app == "localm"`` makes
        this backend treat the server as a localm (grammar, the server's window,
        its routing fields); any other answer, or none, leaves it a third-party
        server."""
        base = self._base_url
        root = base[:-3] if base.endswith("/v1") else base
        from localm.debuglog import logger
        try:
            data = self._read_identity(f"{root}/whoami")
        except Exception as exc:
            logger.debug("coder identity probe: no usable answer from %s/whoami "
                         "(%s: %s); treated as a third-party server",
                         root, type(exc).__name__, exc)
            return
        from localm.instances import APP_NAME
        if isinstance(data, dict) and data.get("app") == APP_NAME:
            self._local_server = True
            self._grammar = not self.anthropic
            logger.debug("coder identity probe: %s is a localm server", root)
        else:
            logger.debug("coder identity probe: %s/whoami is not a localm "
                         "server; treated as a third-party server", root)

    def _read_identity(self, url: str) -> Optional[dict]:
        """The JSON object *url* answers with, read without a credential, or
        None when the answer is not a 200 with a JSON object. The whole exchange
        (DNS, connect, headers, body) gets ``_IDENTIFY_TIMEOUT_S`` seconds in
        all and the body at most ``_IDENTIFY_MAX_BYTES`` bytes; an answer over
        either limit is None. The exchange runs on its own thread so the caller
        never waits past the deadline; a thread still reading is cut off by
        closing its response."""
        box: dict = {}

        def _run() -> None:
            try:
                box["data"] = self._fetch_identity(url, box)
            except Exception as exc:
                box["exc"] = exc

        worker = threading.Thread(target=_run, daemon=True,
                                  name="coder-identity-probe")
        worker.start()
        worker.join(_IDENTIFY_TIMEOUT_S)
        if worker.is_alive():
            resp = box.get("resp")
            if resp is not None:
                threading.Thread(target=resp.close, daemon=True,
                                 name="coder-identity-close").start()
            return None
        if "exc" in box:
            raise box["exc"]
        return box.get("data")

    def _fetch_identity(self, url: str, box: dict) -> Optional[dict]:
        """The exchange of ``_read_identity``; the response is put in *box* so
        the caller can close it at the deadline."""
        import json as _json
        resp = self._get(url, credentials=False, timeout=_IDENTIFY_TIMEOUT_S,
                         stream=True)
        box["resp"] = resp
        try:
            if resp.status_code != 200:
                return None
            raw = b""
            for chunk in resp.iter_content(chunk_size=1024):
                raw += chunk
                if len(raw) > _IDENTIFY_MAX_BYTES:
                    return None
        finally:
            resp.close()
        try:
            data = _json.loads(raw)
        except (ValueError, RecursionError):
            return None
        return data if isinstance(data, dict) else None

    def identify(self) -> bool:
        """Whether this backend's server is a localm, asking an explicit
        ``--url`` server once if that has not happened yet (a contact with the
        server)."""
        return self._is_local_server

    @property
    def ctx_window_pending(self) -> bool:
        """True while this backend talks to a localm server whose context window
        is not known yet: the model has not loaded and no reply has reported the
        window (``usage.context_capacity``). A caller waits for it instead of
        budgeting against an assumed size."""
        return (self._is_local_server and self._ctx_capacity is None
                and self._replies == 0)

    @property
    def supports_native_tools(self) -> bool:
        """Does this backend send ``native_tools`` to the CONNECTED server?

        False for localm's OWN server: the session there runs on the XML
        tool-call convention its system prompt teaches, grammar-constrained
        (``supports_grammar``), and a body that also carried ``tools`` would
        make the server describe the tools to the model a second time and
        refuse the grammar. ``_body`` leaves ``tools`` and ``tool_choice`` out
        for it.

        True for everything else - the OpenAI and Anthropic backends are built
        with ``native_tools=True`` because those APIs implement it, and a
        third-party OpenAI-compatible server reached by ``--url`` (Ollama,
        vLLM, LM Studio) is the case the flag exists for.

        A capability QUESTION rather than a value folded into ``native_tools``
        itself, so the requested value and the effective one stay
        distinguishable and a caller that asked for something it did not get can
        be told."""
        return not self._is_local_server

    def context_capacity(self) -> Optional[int]:
        """The loaded model's RESOLVED context ceiling from the server's
        /v1/config (VRAM-derived under ctx_auto), cached after the first
        successful fetch. Lets the coder budget its history against the real
        window instead of a static 4096 default. Best-effort: None on any error
        (the caller falls back to its default). A localm server exposes it at
        /v1/config; a llama-server at ``/props`` (see ``_llama_server_ctx``);
        any other server stays None.

        A localm server also reports which model that ceiling belongs to
        (``effective_ctx_model``). When it names a model other than this
        backend's current one, nothing is cached and None is returned: the
        ceiling is the previous model's, and the answer is fetched again on
        the next call. The model is this backend's when the server names it by
        its display name or by the name a request can use (``effective_ctx_model_key``),
        or when this backend names no model of its own (the ``localm``
        placeholder, which the server resolves to its active model). A server
        that does not report the model is cached as before."""
        if self.record_api is not None:
            if self.anthropic:
                return self._model_facts().get("window")
            return self._ctx_capacity or openai_responses.window(self._model)
        if self._ctx_capacity_cached:
            return self._ctx_capacity
        self.identify()
        latch = True
        try:
            url = f"{self._base_url}/config"
            resp = self._get(url)
            self.ctx_unknown_reason = None
            if resp.status_code in (401, 403):
                self.ctx_unknown_reason = (
                    f"the server refused the window request (HTTP "
                    f"{resp.status_code}): it wants an API key or this "
                    "instance's token")
                from localm.debuglog import logger
                logger.debug(
                    "coder context probe: GET %s refused (HTTP %s): the server "
                    "wants an API key or this instance's token and the backend "
                    "holds none that it accepts; the window is read from the "
                    "first reply instead", url, resp.status_code)
            if resp.ok:
                body = resp.json()
                v = body.get("effective_ctx_max")
                reported = body.get("effective_ctx_model", self._model)
                key = body.get("effective_ctx_model_key")
                mine = (reported == self._model or key == self._model
                        or self._model in ("", "localm"))
                if not mine or reported is None:
                    latch = False
                    self.ctx_unknown_reason = "the model is not loaded yet"
                elif isinstance(v, int) and v > 0:
                    self._ctx_capacity = v
                else:
                    self.ctx_unknown_reason = "the server reported no window"
            elif resp.status_code not in (401, 403):
                self.ctx_unknown_reason = (
                    f"the server answered the window request with HTTP "
                    f"{resp.status_code}")
            if latch and self._ctx_capacity is None and not self._is_local_server:
                self._ctx_capacity = self._llama_server_ctx()
        except Exception as exc:
            self._ctx_capacity = None
            self.ctx_unknown_reason = (
                f"the server did not answer the window request "
                f"({type(exc).__name__})")
        self._ctx_capacity_cached = latch
        return self._ctx_capacity

    def refresh_context_capacity(self) -> Optional[int]:
        """The context ceiling a localm server recomputes from the memory
        available now (``/v1/config?refresh=1``), kept as this backend's
        ``context_capacity()`` when it belongs to this backend's model. Any
        other server, a refused or failed request (logged at DEBUG), or a
        ceiling of another model leaves ``context_capacity()`` as it was and
        returns it."""
        if not self._is_local_server:
            return self.context_capacity()
        try:
            resp = self._get(f"{self._base_url}/config?refresh=1")
            body = resp.json() if resp.ok else {}
        except Exception as exc:
            from localm.debuglog import logger
            logger.debug("coder context: refreshing the window failed (%s)",
                         type(exc).__name__)
            return self.context_capacity()
        v = body.get("effective_ctx_max")
        reported = body.get("effective_ctx_model", self._model)
        mine = (reported == self._model or body.get("effective_ctx_model_key") == self._model
                or self._model in ("", "localm"))
        if mine and isinstance(v, int) and not isinstance(v, bool) and v > 0:
            self._ctx_capacity = v
            self._ctx_capacity_cached = True
        return self.context_capacity()

    def count_prompt_tokens(self, messages: list[dict]) -> Optional[int]:
        """The tokens *messages* (the system prompt first) take as a prompt of
        the server's model, counted by that model's own tokenizer through the
        server's ``/v1/messages/count_tokens``. None for a server that is not
        a localm, when the server says its count is an estimate (``localm_exact``
        not true, also an older server that does not say), or when the count
        fails (logged at DEBUG)."""
        if not self._is_local_server:
            return None
        from localm.inference.compact import COUNT_CLIENT_MARGIN_S, COUNT_WAIT_S
        system = None
        rest = list(messages)
        if rest and rest[0].get("role") == "system":
            system = str(rest.pop(0).get("content", ""))
        body = {"model": self._asked_model(), "messages": rest}
        if not self.loads_models:
            body["load_model"] = False
        if system is not None:
            body["system"] = system
        try:
            started = time.monotonic()
            resp = _post_with_retry(
                f"{self._base_url}/messages/count_tokens", headers=self._headers(),
                json_body=body, timeout=COUNT_WAIT_S + COUNT_CLIENT_MARGIN_S,
                verify=self._verify, retry_503=False, pinned=self._pinned)
            from localm.debuglog import logger
            if not resp.ok:
                logger.debug("coder context: the server's token count answered HTTP %s",
                             resp.status_code)
                return None
            answer = resp.json()
            n = answer.get("input_tokens")
            if n is not None and answer.get("localm_exact") is not True:
                logger.debug("coder context: the server's count of %s prompt tokens is "
                             "an estimate, not used", n)
                return None
            logger.debug("coder context: the server counted %s prompt tokens in %.0f ms",
                         n, (time.monotonic() - started) * 1000)
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("coder context: the server's token count failed (%s: %s)",
                         type(e).__name__, e)
            return None
        return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None

    def tool_format_signals(self) -> tuple:
        """``(tool format, template reasoning, model name)`` of this backend's
        model, for the coder's tool-call format.

        From a localm server's ``/v1/config`` (``tool_format``,
        ``chat_template_reasoning``) when the model it reports
        (``effective_ctx_model``) is this backend's; that answer is kept until
        the model changes (``set_model``). A backend that names no model of its
        own ("" or the "localm" placeholder) runs whatever model the server has
        loaded, which can change on the server, so its answer is read each time
        and never kept. While the server has not loaded the model yet, a server
        on this machine's loopback answers from the model's own file in the
        local registry (``capabilities.model_tool_format``), not kept.
        ``(None, None, model)`` for any other server or a failed read."""
        if not self._is_local_server:
            return None, None, self._model
        placeholder = self._model in ("", "localm")
        kept = self._tool_format_kept
        if kept is not None and kept[0] == self._model and not placeholder:
            return kept[1]
        self._call_markers_kept = None
        try:
            resp = self._get(f"{self._base_url}/config")
            body = resp.json() if resp.ok else {}
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("coder tool format: GET /v1/config failed (%s: %s)",
                         type(e).__name__, e)
            body = {}
        if not isinstance(body, dict):
            body = {}
        reported = body.get("effective_ctx_model")
        key = body.get("effective_ctx_model_key")
        fmt = body.get("tool_format")
        mine = isinstance(reported, str) and (
            reported == self._model or key == self._model or placeholder)
        if mine and isinstance(fmt, str):
            self._call_markers_kept = (self._model, _markers_of(body.get("tool_call_markers")))
            reasoning = body.get("chat_template_reasoning")
            answer = (fmt, reasoning if isinstance(reasoning, bool) else None,
                      reported or self._model)
            if not placeholder:
                self._tool_format_kept = (self._model, answer)
            return answer
        return self._local_registry_format()

    def tool_call_markers(self) -> tuple:
        """``(openers, closers)``: the model's own tool-call openings and
        closings (``capabilities.path_call_markers``), read with the tool
        format (:meth:`tool_format_signals`): from a localm server's
        ``/v1/config`` (``tool_call_markers``), else from this machine's
        registry entry of the model while the server on the loopback has not
        loaded it. ``((), ())`` for any other server or a failed read."""
        self.tool_format_signals()
        kept = self._call_markers_kept
        if kept is not None and kept[0] == self._model:
            return kept[1]
        return (), ()

    def _local_registry_format(self) -> tuple:
        """``(tool format, template reasoning, model)`` read from this machine's
        registry entry of this backend's model, when the server is on the
        loopback; ``(None, None, model)`` otherwise."""
        from urllib.parse import urlsplit

        from localm.bindhost import is_loopback_host
        if (not is_loopback_host(urlsplit(self._base_url).hostname or "")
                or self._model in ("", "localm")):
            return None, None, self._model
        try:
            from localm.model_manager.capabilities import (
                model_call_markers, model_reasoning_capability, model_tool_format)
            answer = (model_tool_format(self._model),
                      model_reasoning_capability(self._model), self._model)
            self._call_markers_kept = (self._model, model_call_markers(self._model))
            return answer
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("coder tool format: the local registry could not be read "
                         "for %r (%s: %s)", self._model, type(e).__name__, e)
            return None, None, self._model

    def _get(self, url: str, *, credentials: bool = True, timeout: float = 15,
             stream: bool = False):
        """One GET of *url* with this backend's headers (none when *credentials*
        is False), TLS setting and address pinning; redirects are refused."""
        headers = self._headers() if credentials else {}
        if self._pinned:
            from localm import netpolicy
            resp = netpolicy.pinned_request(
                "GET", url, headers=headers, timeout=timeout, stream=stream,
                verify=self._verify, allow_redirects=False)
        else:
            resp = requests.get(url, headers=headers, timeout=timeout,
                                stream=stream, verify=self._verify,
                                allow_redirects=False, **direct(url))
        _raise_on_redirect(resp, url)
        return resp

    def _llama_server_ctx(self) -> Optional[int]:
        """The per-slot context size llama-server reports at ``/props``
        (``default_generation_settings.n_ctx``), read from the server root
        above this backend's ``/v1`` base URL; None for any server that does not
        answer it that way."""
        base = self._base_url
        root = base[:-3] if base.endswith("/v1") else base
        try:
            resp = self._get(f"{root}/props")
            if not resp.ok:
                return None
            n = resp.json()["default_generation_settings"]["n_ctx"]
        except Exception:
            return None
        return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None

    def probe(self, timeout: float = 10.0) -> dict:
        """One read-only GET of ``<base_url>/models``, reporting whether the
        server answers at all.

        Returns ``{"url": str, "status": int | None, "models": list[str] | None,
        "error": str | None}``. ``url`` is the address probed; ``status`` is
        the HTTP status (None when no response arrived, with the reason in
        ``error``); ``models`` is the id
        list when the body is an OpenAI-style ``{"data": [{"id": ...}]}`` list,
        else None. Never raises."""
        url = f"{self._base_url}/models"
        try:
            if self._pinned:
                from localm import netpolicy
                resp = netpolicy.pinned_request(
                    "GET", url, headers=self._headers(), timeout=timeout,
                    verify=self._verify, allow_redirects=False)
            else:
                resp = requests.get(url, headers=self._headers(), timeout=timeout,
                                    verify=self._verify, allow_redirects=False,
                                    **direct(url))
        except Exception as exc:                               # noqa: BLE001
            return {"url": url, "status": None, "models": None,
                    "error": f"{type(exc).__name__}: {exc}"}
        models = None
        if resp.ok:
            try:
                data = resp.json().get("data")
                if isinstance(data, list):
                    models = [str(m["id"]) for m in data
                              if isinstance(m, dict) and "id" in m]
            except Exception:                                  # noqa: BLE001
                models = None
        return {"url": url, "status": resp.status_code, "models": models,
                "error": None}

    @property
    def can_load_models(self) -> bool:
        """True when this backend's server is localm's own, so ``load_model``
        loads and validates the name; False when it has no load endpoint and
        ``load_model`` does nothing."""
        return self._is_local_server

    def load_model(self, model: str) -> dict:
        """Ask this backend's localm server to load *model* now (POST
        /v1/models/load) and return the server's JSON answer, whose ``status``
        is ``loaded``, ``already_loaded`` or ``peer_routed``.

        Raises CoderServerError with the server's explanation when the server
        refuses (an unregistered model is a 404 listing the registered ones, a
        load that failed, was superseded or was cancelled is a 503) and
        CoderAuthError on a 401/403. Returns ``{}`` without any request for a
        server that is not localm's own, which has no load endpoint and loads
        a model when a request names it."""
        if not self._is_local_server:
            return {}
        from urllib.parse import urlencode
        url = f"{self._base_url}/models/load?{urlencode({'model': model})}"
        _note_server_entry(url)
        try:
            headers, timeout = self._headers(), self._call_timeout()
            if self._pinned:
                from localm import netpolicy
                resp = _interruptible_call(lambda: netpolicy.pinned_request(
                    "POST", url, headers=headers, timeout=timeout,
                    verify=self._verify, allow_redirects=False))
            else:
                resp = _interruptible_call(lambda: requests.post(
                    url, headers=headers, timeout=timeout, verify=self._verify,
                    allow_redirects=False, **direct(url)))
        except _LOST_SERVER_ERRORS as exc:
            mapped = _lost_server_error(exc, url, mid_reply=False)
            if mapped is None:
                raise
            raise mapped from exc
        _raise_on_redirect(resp, url)
        if resp.status_code == 403:
            detail = _response_detail(resp)
            raise CoderAuthError(
                f"The server refused to load {model} (HTTP 403"
                f"{': ' + detail if detail else ''}). The API key was accepted "
                "but may not load models: switching models needs the models:write "
                "scope. Use the owner key (`localm key show --reveal`) or a key "
                "minted with models:write.")
        _raise_for_status(resp, self._auth_advice(), self._sent_key)
        from localm.jsonreply import response_json
        body = response_json(resp)
        return body if isinstance(body, dict) else {}

    @property
    def model_id(self) -> str:
        return self._model

    def _auth_advice(self) -> str:
        """How to supply the key this backend's server wants, for an auth error."""
        provider = providers.by_base_url(self._base_url)
        if provider is None and self.anthropic:
            provider = providers.PROVIDERS["anthropic"]
        if provider is not None:
            from localm.model_source_credentials import env_name
            variable = env_name(provider.credential_key)
            if callable(self._api_key):
                return self._saved_key(provider).advice()
            return (f"Set the {variable} environment variable to a valid "
                    f"{provider.label} API key.")
        if self._is_local_server:
            return _LOCALM_KEY_ADVICE
        return ("Pass the key this server expects with `--api-key <key>` or set "
                "the LOCALM_API_KEY environment variable. For a localm server, "
                "`localm key show --reveal` shows its key.")

    def _saved_key(self, provider) -> providers.SavedKey:
        """This backend's key function for *provider*: its own when it is a
        ``SavedKey``, else the owner's."""
        if isinstance(self._api_key, providers.SavedKey):
            return self._api_key
        return providers.saved_key(provider.name)

    def set_model(self, model: str, *, pinned: Optional[bool] = None) -> None:
        """Repoint this backend at a different model NAME, in place. *pinned*,
        when given, also sets ``model_pinned``.

        Every chat()/chat_stream() call sends ``self._model`` in the request
        body (see _body()/_anthropic_body()), so this is the one thing a caller
        needs to change to make a live session's NEXT request target a
        different model - no new backend/Agent needed, so conversation history
        survives. Mirrors set_tools()'s in-place-mutation shape.

        Also drops the cached context_capacity(): that value is per-MODEL
        (the server's /v1/config reports the currently loaded model's ceiling),
        so a switch must re-fetch it or the coder keeps budgeting history
        against the OLD model's window."""
        self._model = model
        if pinned is not None:
            self.model_pinned = bool(pinned)
        self._ctx_capacity_cached = False
        self._ctx_capacity = None
        self._replies = 0
        self.ctx_unknown_reason = None

    def _asked_model(self) -> str:
        """The model the next request names: the one ``model_source`` returns, else this
        backend's own."""
        return (self.model_source() if self.model_source else None) or self._model

    def _note_routing(self, headers) -> None:
        """Record the ``note`` of the ``X-Localm-Model-Routing`` response header
        in ``routing_note`` when the reply was neither routed nor pinned, which
        is when the server kept this session's model because a model that
        could have answered was skipped or failed to load. Any other reply
        clears ``routing_note``. A note different from the previous one is
        passed to ``on_routing_note``. A reply the server routed to another
        model (``routed`` with a ``resolved`` model other than ``requested``)
        passes a note naming both to ``on_routing_note`` when that model differs
        from the one the previous routed reply named."""
        import json as _json
        getter = getattr(headers, "get", None)
        raw = getter("X-Localm-Model-Routing") if callable(getter) else None
        note = None
        routed_to = None
        data = None
        if isinstance(raw, str) and raw:
            try:
                data = _json.loads(raw)
            except (ValueError, RecursionError):
                data = None
            if isinstance(data, dict) and not data.get("routed") \
                    and not data.get("pinned"):
                text = data.get("note")
                if isinstance(text, str) and text:
                    note = text
            elif isinstance(data, dict) and data.get("routed"):
                resolved, requested = data.get("resolved"), data.get("requested")
                if isinstance(resolved, str) and resolved and resolved != requested:
                    routed_to = resolved
        previous, self.routing_note = self.routing_note, note
        if note and note != previous and self.on_routing_note is not None:
            self.on_routing_note(note)
        previous_routed = getattr(self, "_routed_to", None)
        self._routed_to = routed_to
        if routed_to and routed_to != previous_routed and self.on_routing_note is not None:
            requested = (data.get("requested") if isinstance(data, dict) else None) or self._model
            self.on_routing_note(
                f"This reply came from {routed_to}, not {requested}: the server "
                "picked a model that can serve this request. Pin the model to "
                f"always use {requested}.")

    def _note_answer(self, model, usage) -> None:
        """Record which model answered, and the context capacity it reported
        (``usage.context_capacity``), which then answers ``context_capacity()``
        in place of the loaded model's."""
        self._replies += 1
        if isinstance(model, str) and model:
            self.answered_model = model
        cap = usage.get("context_capacity") if isinstance(usage, dict) else None
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            self._ctx_capacity = cap
            self._ctx_capacity_cached = True

    @property
    def last_usage(self) -> dict:
        """Usage dict from the most recent call: {prompt_tokens, completion_tokens, total_tokens}."""
        return dict(self._last_usage)

    @property
    def last_reasoning(self) -> str:
        """The most recent call's full reasoning text (``reasoning_content``),
        or ``""`` when the model/server did not emit one. ``chat()`` populates this
        directly; ``chat_stream()`` accumulates it from the same deltas passed to
        ``on_reasoning`` as they arrive. Mirrors ``last_usage``'s pull-after-call
        pattern - for a caller (e.g. a non-interactive or silent agent turn) that
        has no live callback wired up but still wants the reasoning for its own
        audit record."""
        return self._last_reasoning

    @property
    def record_api(self):
        """The module object a :class:`ProviderRecord` of this backend is built
        with, for a backend on Anthropic's or OpenAI's own address; None for any
        other server."""
        provider = providers.by_base_url(self._base_url)
        if provider is None:
            return None
        if self.anthropic:
            return anthropic_api.API if provider.name == "anthropic" else None
        return openai_responses.API if provider.name == "openai" else None

    # What a provider call says to the user, taken with pop_notices().
    _notices: _PerThread = _PerThread({})

    def _say_once(self, key: str, text: str) -> None:
        said = vars(self).setdefault("_said", set())
        if key not in said:
            said.add(key)
            self._notices = {**self._notices, key: text}

    def pop_notices(self) -> list:
        """The notices of this thread's calls not taken yet, oldest first."""
        notices, self._notices = self._notices, {}
        return list(notices.values())

    def provider_models(self) -> model_catalog.ModelList:
        """The models the provider of this backend's base URL lists for its
        key. ``problem`` says why there is no list; never raises."""
        from localm import netpolicy
        provider = providers.by_base_url(self._base_url)
        if provider is None:
            return model_catalog.ModelList(problem="This server is not a provider.")
        unread = f"{provider.label}'s model list could not be read"
        rows: list = []
        after = ""
        try:
            for _ in range(_MODEL_LIST_PAGES):
                query: dict = {"limit": 1000} if self.anthropic else {}
                if after:
                    query["after_id" if self.anthropic else "after"] = after
                url = f"{self._base_url}/models"
                resp = self._get(f"{url}?{urlencode(query)}" if query else url)
                if resp.status_code in (401, 403):
                    return model_catalog.ModelList(problem=(
                        f"{provider.label} refused the key (HTTP "
                        f"{resp.status_code}), so its model list could not be read."))
                if not resp.ok:
                    return model_catalog.ModelList(
                        problem=f"{unread} (HTTP {resp.status_code}).")
                page = resp.json()
                data = page.get("data") if isinstance(page, dict) else None
                if not isinstance(data, list):
                    return model_catalog.ModelList(
                        problem=f"{unread} (unreadable answer).")
                rows.extend(data)
                last = page.get("last_id")
                if not page.get("has_more") or not isinstance(last, str) or last == after:
                    break
                after = last
        except CoderAuthError as e:
            return model_catalog.ModelList(problem=str(e))
        except netpolicy.NetworkPolicyError as e:
            why = (f"{unread} (no answer)." if isinstance(e, netpolicy.UnresolvableHost)
                   else str(e))
            return model_catalog.ModelList(problem=why)
        except (requests.RequestException, ValueError, RecursionError,
                RuntimeError, OSError) as e:
            from localm.debuglog import logger
            logger.debug("coder: model list not read: %s", type(e).__name__)
            return model_catalog.ModelList(problem=f"{unread} (no answer).")
        return model_catalog.ModelList(model_catalog.parse(provider.name, rows))

    def provider_model_check(self, model: str) -> model_catalog.ModelCheck:
        """Ask the provider of this backend's base URL whether it has *model*
        for its key: not found on HTTP 404 and for a retired or shut-down
        model. ``found`` is None, with ``problem``, when it cannot be asked;
        never raises."""
        from localm import netpolicy
        provider = providers.by_base_url(self._base_url)
        if provider is None:
            return model_catalog.ModelCheck(None, "This server is not a provider.")
        unasked = f"{provider.label} could not be asked about it"
        try:
            resp = self._get(f"{self._base_url}/models/{quote(model, safe='')}")
            if resp.status_code == 404:
                return model_catalog.ModelCheck(False)
            if resp.status_code in (401, 403):
                return model_catalog.ModelCheck(None, (
                    f"{provider.label} refused the key (HTTP {resp.status_code})."))
            if not resp.ok:
                return model_catalog.ModelCheck(
                    None, f"{unasked} (HTTP {resp.status_code}).")
            row = resp.json()
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                return model_catalog.ModelCheck(None, f"{unasked} (unreadable answer).")
        except CoderAuthError as e:
            return model_catalog.ModelCheck(None, str(e))
        except netpolicy.NetworkPolicyError as e:
            why = (f"{unasked} (no answer)." if isinstance(e, netpolicy.UnresolvableHost)
                   else str(e))
            return model_catalog.ModelCheck(None, why)
        except (requests.RequestException, ValueError, RecursionError,
                RuntimeError, OSError) as e:
            from localm.debuglog import logger
            logger.debug("coder: model not checked: %s", type(e).__name__)
            return model_catalog.ModelCheck(None, f"{unasked} (no answer).")
        return model_catalog.ModelCheck(not model_catalog.gone(row))

    def _model_facts(self) -> dict:
        """What Anthropic's models endpoint states for this model, asked once per
        model; {} when it cannot be read."""
        cache = vars(self).setdefault("_facts", {})
        if self._model not in cache:
            facts: dict = {}
            answered = False
            try:
                resp = self._get(f"{self._base_url}/models/{self._model}")
                if resp.ok:
                    facts = anthropic_api.model_facts(resp.json())
                answered = resp.ok or resp.status_code == 404
            except (requests.RequestException, ValueError, RecursionError) as e:
                from localm.debuglog import logger
                logger.debug("coder: model entry of %s not read: %s",
                             self._model, type(e).__name__)
            if not answered:
                return facts
            cache[self._model] = facts
        return cache[self._model]

    def _refuses(self, setting: str) -> bool:
        return (self._model, setting) in self.__dict__.get("_refused", set())

    def _provider_body(self, record: ProviderRecord, stream: bool, max_tokens,
                       settings: dict, side_call: bool) -> tuple:
        """``(body, extra headers)`` of one provider request."""
        settings = {k: v for k, v in settings.items()
                    if v is not None and not self._refuses(k)}
        cap = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else None
        if side_call and cap:
            cap += _THINKING_ROOM
        if not self.anthropic:
            body = openai_responses.body(
                self._model, record.system, record.items, record.tools, stream=stream,
                max_tokens=cap, settings=settings, offered=record.offered)
            return body, {}
        facts = self._model_facts()
        limit = facts.get("max_tokens") or anthropic_api.DEFAULT_MAX_TOKENS
        editing = facts.get("context_editing", True) and not self._refuses("context_management")
        body, betas = anthropic_api.body(
            self._model, record.system, record.items, record.tools, stream=stream,
            max_tokens=min(cap, limit) if cap else limit, settings=settings,
            thinking=bool(facts.get("adaptive")) and not self._refuses("thinking"),
            clear_window=facts.get("window") if editing else None)
        if self._refuses("cache_control"):
            body.pop("cache_control", None)
        return body, ({"anthropic-beta": ",".join(betas)} if betas else {})

    def _refused_setting(self, message: str, body: dict) -> str:
        """The optional part of *body* that the refusal *message* names, or ""."""
        low = message.lower()
        for setting in ("temperature", "top_p", "top_k", "thinking",
                        "context_management", "cache_control"):
            if setting in body and setting in low:
                return setting
        if any(word in low for word in (
                "tool_addition", "tool_removal", "defer_loading", "inline-tools",
                "additional_tools", "role 'system'", "role `system`", 'role "system"')):
            return "inline"
        if "context-management" in low and "context_management" in body:
            return "context_management"
        return ""

    def _provider_send(self, messages: list[dict], kwargs: dict, stream: bool) -> tuple:
        """Send *messages* to Anthropic or OpenAI from a record and return
        ``(record, response)``. A refusal of an optional part is sent once more
        without it; a refusal of old reasoning starts the record again once."""
        record = kwargs.pop("record", None)
        tool_sets = kwargs.pop("tool_sets", None)
        settings = {**self._extra, **(kwargs.pop("user_params", None) or {})}
        max_tokens = settings.pop("max_tokens", None) or kwargs.pop("max_tokens", None)
        system = ""
        history = messages
        if history and history[0].get("role") == "system":
            system, history = str(history[0].get("content", "")), history[1:]
        side_call = record is None or record.side
        if record is None:
            record = ProviderRecord(self.record_api)
        tools, offered = tool_sets if tool_sets is not None else ([], set())
        url = (f"{self._base_url}/messages" if self.anthropic
               else f"{self._base_url}/responses")
        rebound = False
        while True:
            if record.inline and self._refuses("inline"):
                record.set_in_place()
            record.sync(system, history, tools, offered)
            record.request_started()
            body, extra_headers = self._provider_body(
                record, stream, max_tokens, settings, side_call)
            resp = _post_with_retry(
                url, headers={**self._headers(), **extra_headers}, json_body=body,
                timeout=self._call_timeout(), stream=stream, verify=self._verify,
                pinned=self._pinned)
            if resp.status_code != 400:
                break
            detail = _response_detail(resp, self._sent_key)
            if not rebound and "different conversation" in detail.lower():
                rebound = True
                record.invalidate()
                from localm.debuglog import logger
                logger.warning(
                    "coder: the provider refused earlier reasoning as belonging to "
                    "another conversation; this is a localm defect. Starting the "
                    "record again.")
                self._say_once("rebound", "The provider refused the earlier reasoning "
                               "(a localm error, logged). Continuing without it.")
                resp.close()
                continue
            setting = self._refused_setting(detail, body)
            if not setting or self._refuses(setting):
                break
            vars(self).setdefault("_refused", set()).add((self._model, setting))
            if setting != "inline":
                self._say_once(f"refused:{setting}", f"{self._model} does not accept "
                               f"{setting}; it was left out.")
            resp.close()
        _raise_for_status(resp, self._auth_advice(), self._sent_key)
        return record, resp

    def _provider_done(self, record: ProviderRecord, reply: ProviderReply) -> str:
        """Note *reply*'s usage, finish reason and reasoning, keep it in *record*
        and return the text of its tool calls in the coder's call format, "" for
        none."""
        self._last_usage = reply.usage
        self._last_reasoning = reply.reasoning
        self.last_finish_reason = reply.finish
        if reply.keep:
            record.add_reply(reply.raw, text=reply.text, cut=reply.cut,
                             calls=[(i, n, {} if a is None else a)
                                    for i, n, a in reply.calls])
        else:
            record.discard_reply()
        if reply.removed_reasoning:
            from localm.debuglog import logger
            logger.warning("coder: the provider left out earlier reasoning: %s",
                           sorted({str(r.get("reason")) for r in reply.removed_reasoning}))
        if not reply.calls or reply.refusal:
            return ""
        return self._tool_calls_to_xml(
            [{"function": {"name": name, "arguments":
                           reply.raw_arguments.get(call_id, "") if args is None
                           else json.dumps(args)}}
             for call_id, name, args in reply.calls],
            cut=reply.finish == "length")

    def _refusal_text(self, reply: ProviderReply) -> str:
        return (f"\n[The provider's model refused this request: {reply.refusal}]"
                if reply.refusal else "")

    def _provider_chat(self, messages: list[dict], kwargs: dict) -> str:
        record, resp = self._provider_send(messages, kwargs, stream=False)
        from localm.jsonreply import response_json
        data = response_json(resp)
        module = anthropic_api if self.anthropic else openai_responses
        try:
            reply = module.read_reply(data)
        except ProviderError as e:
            raise CoderServerError(self._provider_failure(e)) from e
        calls = self._provider_done(record, reply)
        text = reply.text + self._refusal_text(reply)
        if calls:
            text = (text + "\n" + calls).strip() if text else calls
        return text

    def _provider_failure(self, error: ProviderError) -> str:
        return ("The provider reported an error in the reply, so it was not "
                f"finished: {_without_key(str(error), self._sent_key)}")

    def _provider_stream(self, messages: list[dict], on_reasoning, kwargs: dict
                         ) -> Iterator[str]:
        record, resp = self._provider_send(messages, kwargs, stream=True)
        module = anthropic_api if self.anthropic else openai_responses
        reader = module.StreamReader()
        url = f"{self._base_url}/messages" if self.anthropic else f"{self._base_url}/responses"
        with resp:
            for line in _guarded_lines(resp, url):
                if not line:
                    continue
                text = line.decode() if isinstance(line, bytes) else line
                if not text.startswith("data:"):
                    continue
                text = text[len("data:"):].strip()
                if not text or text == "[DONE]":
                    continue
                try:
                    event = json.loads(text)
                except (ValueError, RecursionError):
                    continue
                try:
                    piece, reasoning = reader.feed(event)
                except ProviderError as e:
                    raise CoderServerError(self._provider_failure(e)) from e
                if reasoning and on_reasoning is not None:
                    try:
                        on_reasoning(reasoning)
                    except Exception:
                        pass  # a broken sink must not kill the stream
                if piece:
                    yield piece
                if reader.done:
                    break
        if not reader.done:
            raise _incomplete_reply(url)
        reply = reader.reply()
        applied = getattr(reader, "applied_edits", None)
        if applied:
            from localm.debuglog import logger
            logger.debug("coder: the provider cleared old tool results: %s", applied)
        calls = self._provider_done(record, reply)
        if reply.refusal:
            yield self._refusal_text(reply)
        if calls:
            yield "\n" + calls

    def set_tools(self, tool_defs: list) -> None:
        """
        Register OpenAI-format tool definitions for native function calling.

        Each entry should be a dict of the form::

            {
                "type": "function",
                "function": {
                    "name": "...",
                    "description": "...",
                    "parameters": {"type": "object", "properties": {...}, "required": [...]}
                }
            }
        """
        self._tool_defs = tool_defs

    def _flush_tool_calls_as_xml(self, tc_buf: dict) -> Optional[str]:
        """
        The trailing '\\n' + XML block for accumulated streaming tool-call
        chunks (index -> {"name", "arguments"}), or None if none were
        accumulated.

        Shared by chat_stream's and _anthropic_stream's identical tail blocks.
        """
        if not tc_buf:
            return None
        ordered = [tc_buf[i] for i in sorted(tc_buf)]
        xml = self._tool_calls_to_xml([
            {"function": {"name": t["name"], "arguments": t["arguments"]}}
            for t in ordered
        ], cut=self.last_finish_reason == "length")
        return "\n" + xml

    @staticmethod
    def _tool_calls_to_xml(tool_calls: list, cut: bool = False) -> str:
        """Convert an OpenAI tool_calls list to our internal json call format
        (``tool_formats.JSON.render_call``).

        A call whose arguments are not one JSON object (cut off, not an object,
        or a key written twice) is never rendered as a call that can run: it is
        rendered as a call left unfinished. With *cut* (the reply limit ended
        the reply) so is the last call when its arguments are missing."""
        import json as _json

        from localm.inference.tool_formats import JSON
        from localm.plugins.coder.parser import _no_duplicate_keys
        parts = []
        for i, tc in enumerate(tool_calls):
            fn   = tc.get("function", {})
            name = fn.get("name", "")
            raw = fn.get("arguments") or ""
            try:
                args = _json.loads(raw or "{}", object_pairs_hook=_no_duplicate_keys)
            except (ValueError, RecursionError):
                args = None
            if not isinstance(args, dict) or (cut and i == len(tool_calls) - 1 and not raw):
                parts.append(_unfinished_native_call(name, raw))
            else:
                parts.append(JSON.render_call(name, args))
        return "\n".join(parts)

    # ------------------------------------------------------------------ #

    def _current_key(self) -> str:
        """The key to send now. For a provider's base URL it is stripped, and
        raises CoderAuthError when there is none or it is not one printable
        ASCII word. For any other address it is what ``header_key`` returns, and
        CoderAuthError when that refuses it. No message contains the key."""
        key = self._api_key() if callable(self._api_key) else self._api_key
        provider = providers.by_base_url(self._base_url)
        if provider is None:
            from localm.model_source_credentials import header_key
            try:
                return header_key(key or "", alone=self.anthropic)
            except ValueError as e:
                raise CoderAuthError(str(e)) from None
        from localm.model_source_credentials import provider_key_problem
        key = (key or "").strip()
        if not key:
            raise CoderAuthError(f"No {provider.label} API key. {self._auth_advice()}")
        problem = provider_key_problem(key)
        if problem:
            raise CoderAuthError(
                f"The {provider.label} API key cannot be used: {problem}. "
                f"{self._auth_advice()}")
        return key

    def require_key(self) -> None:
        """Raise CoderAuthError when this backend is on a provider's base URL
        and has no usable key; otherwise do nothing."""
        self._current_key()

    def provider_key_source(self) -> Optional[tuple]:
        """``(provider, source)`` for a backend on a provider's base URL, else
        None. *source* is "saved", "env", "session" (a key given to this
        backend), "unreadable" (the store file cannot be read) or None."""
        provider = providers.by_base_url(self._base_url)
        if provider is None:
            return None
        if callable(self._api_key):
            return provider, self._saved_key(provider).source()
        return provider, "session" if str(self._api_key or "").strip() else None

    def _headers(self) -> dict:
        key = self._current_key()
        self._sent_key = key
        if key != "localm":
            from localm.model_source_credentials import remember_secret
            remember_secret(key)
        if self.anthropic:
            # Anthropic Messages API auth: x-api-key + anthropic-version,
            # never a Bearer Authorization header.
            return {
                "x-api-key": key,
                "anthropic-version": self._ANTHROPIC_VERSION,
                "Content-Type": "application/json",
            }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Client-Id": "coder",
        }
        if self.session_mode and self._is_local_server:
            from localm.audit import SESSION_MODE_HEADER
            headers[SESSION_MODE_HEADER] = str(
                getattr(self.session_mode, "value", self.session_mode))
        if self.model_source is not None:
            from localm.audit import FOLLOW_MODEL_HEADER
            headers[FOLLOW_MODEL_HEADER] = "1"
        return headers

    def _chat_url(self) -> str:
        """The completion endpoint for this backend's protocol."""
        if self.anthropic:
            return f"{self._base_url}/messages"
        return f"{self._base_url}/chat/completions"

    def _with_untrusted_spans(self, messages: list[dict]) -> list[dict]:
        """Carry each message's untrusted character ranges over the wire.

        JSON has nowhere to keep the annotation a ``GuardedText`` content
        carries, so the ranges travel as a sibling ``untrusted_spans`` field
        that localm's own chat route reads back. Only sent to a localm server:
        a third-party endpoint has no use for the field and may reject an
        unknown one. A message with no ranges is passed through untouched, so
        an ordinary request is byte-identical to before.
        """
        if not self._is_local_server:
            return messages
        from localm.textguard import untrusted_spans_of
        out = []
        for msg in messages:
            spans = untrusted_spans_of(msg.get("content"))
            if spans:
                msg = dict(msg)
                msg["content"] = str(msg["content"])
                msg["untrusted_spans"] = [[a, b] for a, b in spans]
            out.append(msg)
        return out

    def _body(self, messages: list[dict], stream: bool, **kwargs) -> dict:
        # ``thinking`` is sent only to a localm server, as
        # chat_template_kwargs.enable_thinking; other servers do not receive it.
        thinking = kwargs.pop("thinking", None)
        tool_defs = kwargs.pop("tool_defs", None)
        if tool_defs is None:
            tool_defs = self._tool_defs
        if self.anthropic:
            return self._anthropic_body(messages, stream, tool_defs=tool_defs, **kwargs)
        if thinking is not None and self._is_local_server:
            kwargs["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        body = {
            "model":    self._asked_model(),
            "messages": self._with_untrusted_spans(messages),
            "stream":   stream,
            **self._extra,
            **kwargs,
        }
        if self.native_tools and tool_defs and not self._is_local_server:
            body["tools"] = tool_defs
            body["tool_choice"] = "auto"
        if self._is_local_server:
            if not self.model_pinned:
                body["pin_model"] = False
            if not self.loads_models:
                body["load_model"] = False
            if self.required_capabilities:
                body["required_capabilities"] = list(self.required_capabilities)
            body.setdefault("context_reserve", self.AGENT_CONTEXT_RESERVE)
        return {k: v for k, v in body.items() if v is not None}

    def _anthropic_body(self, messages: list[dict], stream: bool,
                        tool_defs: list | None = None, **kwargs) -> dict:
        """
        Translate an OpenAI-style message list into the Anthropic Messages
        API request shape:

          - system-role messages are concatenated into a top-level ``system``
            field (Anthropic does not accept a ``system`` role in ``messages``).
          - ``max_tokens`` is required, so a default is supplied when absent.

        *tool_defs* overrides the definitions registered with ``set_tools``
        for this one request; None uses the registered ones.
        """
        if tool_defs is None:
            tool_defs = self._tool_defs
        system_parts: list[str] = []
        convo: list[dict] = []
        for m in messages:
            if m.get("role") == "system":
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        p.get("text", "") for p in content if isinstance(p, dict)
                    )
                if content:
                    system_parts.append(str(content))
            else:
                convo.append(m)

        body: dict = {
            "model":      self._model,
            "messages":   convo,
            "stream":     stream,
            **self._extra,
            **kwargs,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if not body.get("max_tokens"):
            body["max_tokens"] = self._ANTHROPIC_DEFAULT_MAX_TOKENS
        if self.native_tools and tool_defs:
            # Anthropic's tool schema differs from OpenAI's nested form;
            # flatten {"function": {...}} entries to top-level name/schema.
            body["tools"] = [self._anthropic_tool(t) for t in tool_defs]
        return {k: v for k, v in body.items() if v is not None}

    @staticmethod
    def _anthropic_tool(tool_def: dict) -> dict:
        fn = tool_def.get("function", tool_def)
        return {
            "name":         fn.get("name", ""),
            "description":  fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        }

    def _parse_anthropic_response(self, data: dict) -> str:
        """Extract assistant text (and any tool_use blocks) from a Messages response."""
        self.last_finish_reason = _anthropic_finish(data.get("stop_reason"))
        usage = data.get("usage") or {}
        if usage:
            in_tok  = usage.get("input_tokens", 0)
            out_tok = usage.get("output_tokens", 0)
            self._last_usage = {
                "prompt_tokens":     in_tok,
                "completion_tokens": out_tok,
                "total_tokens":      in_tok + out_tok,
            }
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                import json as _json
                tool_calls.append({
                    "function": {
                        "name":      block.get("name", ""),
                        "arguments": _json.dumps(block.get("input", {})),
                    }
                })
        text = "".join(text_parts)
        if tool_calls:
            xml = self._tool_calls_to_xml(
                tool_calls, cut=self.last_finish_reason == "length")
            text = (text + "\n" + xml).strip() if text else xml
        return text

    # ------------------------------------------------------------------ #

    def chat(self, messages: list[dict], **kwargs) -> str:
        typedtext.hand_fields(messages)
        self._last_usage = {}
        self._last_reasoning = ""
        self.last_finish_reason = ""
        self.last_grammar_dropped = self.last_repeating = False
        self.last_reply_compacted = False
        if self.record_api is not None:
            kwargs.pop("on_status", None)
            return self._provider_chat(messages, kwargs)
        resp = _post_with_retry(
            self._chat_url(),
            headers=self._headers(),
            json_body=self._body(messages, stream=False, **kwargs),
            timeout=self._call_timeout(),
            verify=self._verify,
            retry_503=not self._is_local_server,
            pinned=self._pinned,
        )
        _raise_for_status(resp, self._auth_advice(), self._sent_key)
        self._note_routing(getattr(resp, "headers", None))
        self.last_reply_compacted = (
            _header(getattr(resp, "headers", None), "X-Localm-Context-Compacted") == "1")
        from localm.inference.protocol import grammar_dropped_in, repeating_in
        from localm.jsonreply import response_json
        data = response_json(resp)
        if self.anthropic:
            text = self._parse_anthropic_response(data)
            typedtext.hand(text)
            return text
        if data.get("usage"):
            self._last_usage = data["usage"]
        self._note_answer(data.get("model"), data.get("usage"))
        finish = data["choices"][0].get("finish_reason")
        self.last_finish_reason = finish if isinstance(finish, str) else ""
        self.last_grammar_dropped = grammar_dropped_in(data)
        self.last_repeating = repeating_in(data)
        message = data["choices"][0]["message"]
        text    = message.get("content") or ""
        # The server splits a thinking model's reasoning into its own
        # `reasoning_content` field, kept OUT of `text`: unlike HttpEngine's chat
        # REPL, the coder loop has no downstream splitter, so inlining it here
        # would leak raw <think> tags into the visible answer, the audit log, and
        # conversation history. Callers that want it read last_reasoning after
        # this call returns.
        self._last_reasoning = message.get("reasoning_content") or ""
        # Native tool calls: convert to our XML format and append
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            xml = self._tool_calls_to_xml(
                tool_calls, cut=self.last_finish_reason == "length")
            text = (text + "\n" + xml).strip() if text else xml
        if self.last_finish_reason != "error":
            typedtext.hand(text)
            typedtext.hand(self._last_reasoning)
        return text

    @typedtext.remembering_chat
    def chat_stream(self, messages: list[dict],
                    on_reasoning: Optional[Callable[[str], None]] = None,
                    on_status: Optional[Callable[[str, Optional[str]], None]] = None,
                    **kwargs) -> Iterator[str]:
        """Stream the reply's visible pieces. A stream the server opened before
        it finished preparing delivers its routing header in a
        ``localm_headers`` chunk and a refusal as ``localm_error``, raised as
        ``CoderServerError`` with the same message an HTTP error would carry."""
        self.last_repeating = False
        if self.record_api is not None:
            self._last_usage, self._last_reasoning, self.last_finish_reason = {}, "", ""
            self.last_reply_compacted = False
            yield from self._provider_stream(messages, on_reasoning, kwargs)
            return
        if self.anthropic:
            # Anthropic extended-thinking events are a distinct shape this
            # backend does not translate.
            yield from self._anthropic_stream(messages, **kwargs)
            return
        import json as _json

        from localm.inference.protocol import grammar_dropped_in, repeating_in
        self._last_usage = {}
        self._last_reasoning = ""
        self.last_finish_reason = ""
        self.last_grammar_dropped = False
        self.last_reply_compacted = False
        self.last_window_short = False
        _reasoning_parts: list[str] = []
        _last_piece = ""
        # Accumulate streaming native tool_calls: index → {name, arguments_buf}
        _tc_buf: dict[int, dict] = {}
        # The fields that came in pieces, and how many parts of the reply held a choice and
        # how many of them a whole message.
        streamed: set[str] = set()
        parts = whole = 0
        framed = False      # part of an event stream, which says itself when it ends

        with _post_with_retry(
            self._chat_url(),
            headers=self._headers(),
            json_body=self._body(messages, stream=True, **kwargs),
            timeout=self._call_timeout(),
            stream=True,
            verify=self._verify,
            retry_503=not self._is_local_server,
            pinned=self._pinned,
        ) as resp:
            _raise_for_status(resp, self._auth_advice(), self._sent_key)
            headers = getattr(resp, "headers", None)
            if _header(headers, "X-Localm-Context-Compacted") == "1":
                self.last_reply_compacted = True
            routing_noted = bool(_header(headers, "X-Localm-Model-Routing"))
            if routing_noted:
                self._note_routing(headers)
            done = False
            for text in _reply_lines(resp, self._chat_url()):
                if text.startswith("data:"):
                    framed, text = True, text[5:].strip()
                if text == "[DONE]":
                    done = True
                    break
                try:
                    chunk = _json.loads(text)
                except Exception:
                    continue
                # Capture usage from the final stop chunk (sent by localm server)
                if chunk.get("usage"):
                    self._last_usage = chunk["usage"]
                self._note_answer(chunk.get("model"), chunk.get("usage"))
                meta = chunk.get("localm_headers")
                if isinstance(meta, dict):
                    self._note_routing(meta)
                    routing_noted = True
                    if _header(meta, "X-Localm-Context-Compacted") == "1":
                        self.last_reply_compacted = True
                refusal = chunk.get("localm_error")
                if isinstance(refusal, dict):
                    raise CoderServerError(
                        f"HTTP {refusal.get('status')} error from {self._chat_url()}: "
                        f"{_without_key(str(refusal.get('detail') or 'request refused'), self._sent_key)}")
                failure = chunk.get("error")
                if failure:
                    raise self._reported_error(failure)
                choice = (chunk.get("choices") or [{}])[0]
                finish = choice.get("finish_reason")
                if finish == "error":
                    raise CoderServerError(
                        f"server error: {_without_key(_last_piece.strip(), self._sent_key) or 'generation failed'}")
                if isinstance(finish, str) and finish:
                    self.last_finish_reason = finish
                if grammar_dropped_in(chunk):
                    self.last_grammar_dropped = True
                if repeating_in(chunk):
                    self.last_repeating = True
                delta = choice.get("delta")
                parts += bool(chunk.get("choices"))
                # A server that does not stream sends the whole message at once.
                if not delta and isinstance(choice.get("message"), dict):
                    whole += 1
                    delta = {k: v for k, v in choice["message"].items() if k not in streamed}
                    delta["tool_calls"] = [{**call, "index": len(_tc_buf) + i}
                                           for i, call in enumerate(delta.get("tool_calls") or [])]
                else:
                    delta = delta or {}
                    streamed.update(k for k, v in delta.items() if v)
                status = delta.get("status")
                if delta.get("status_code") == "compacting":
                    self.last_reply_compacted = True
                if delta.get("status_code") == "window_short":
                    self.last_window_short = True
                if status and on_status is not None:
                    try:
                        code = delta.get("status_code")
                        args = delta.get("status_args")
                        if isinstance(code, str) and isinstance(args, dict):
                            from localm.inference.protocol import StatusText
                            status = StatusText(status, code, args)
                        on_status(status, code)
                    except Exception:
                        pass  # a broken sink must not kill the stream
                # Reasoning delta: routed to on_reasoning (a SEPARATE channel
                # from the yielded content), never yielded inline - see chat()'s
                # comment and BaseLLMBackend.chat_stream's docstring.
                reasoning = delta.get("reasoning_content") or ""
                if reasoning:
                    _reasoning_parts.append(reasoning)
                    if on_reasoning is not None:
                        try:
                            on_reasoning(reasoning)
                        except Exception:
                            pass  # a broken sink must not kill the stream
                # Regular content tokens
                piece = delta.get("content") or ""
                if piece:
                    _last_piece = piece
                    yield piece
                # Accumulate native tool_call chunks
                for tc_delta in delta.get("tool_calls") or []:
                    idx = tc_delta.get("index", 0)
                    if idx not in _tc_buf:
                        _tc_buf[idx] = {"name": "", "arguments": ""}
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        _tc_buf[idx]["name"] += fn["name"]
                    if args := fn.get("arguments"):
                        _tc_buf[idx]["arguments"] += args if isinstance(args, str) else _json.dumps(args)

        self._last_reasoning = "".join(_reasoning_parts)
        typedtext.hand(self._last_reasoning)
        if not routing_noted:
            self._note_routing(headers)
        if not done and not self.last_finish_reason and (framed or not parts == whole == 1):
            raise _incomplete_reply(self._chat_url())

        # Emit accumulated tool calls as XML after the stream ends
        flushed = self._flush_tool_calls_as_xml(_tc_buf)
        if flushed is not None:
            yield flushed

    def _reported_error(self, failure: Any) -> CoderServerError:
        """The error for the *failure* that a server names in a reply it had begun."""
        detail = failure.get("message") if isinstance(failure, dict) else failure
        detail = _without_key(str(detail or ""), self._sent_key)
        return CoderServerError(
            f"The server at {self._chat_url()} reported an error in the reply, "
            f"so it was not finished: {detail or 'no reason given'}")

    def _anthropic_stream(self, messages: list[dict], **kwargs) -> Iterator[str]:
        """
        Stream from the Anthropic Messages API (SSE).

        Anthropic emits typed events (message_start, content_block_delta with
        ``text_delta``/``input_json_delta``, message_delta with usage). We yield
        text deltas and accumulate tool_use blocks, emitting them as our XML
        format after the stream ends - mirroring the OpenAI path.
        """
        import json as _json
        self._last_usage = {}
        self.last_finish_reason = ""
        self.last_grammar_dropped = False
        in_tok = 0
        # index -> {"name": str, "arguments": str}
        _tc_buf: dict[int, dict] = {}

        with _post_with_retry(
            self._chat_url(),
            headers=self._headers(),
            json_body=self._body(messages, stream=True, **kwargs),
            timeout=self._call_timeout(),
            stream=True,
            verify=self._verify,
            retry_503=not self._is_local_server,
            pinned=self._pinned,
        ) as resp:
            _raise_for_status(resp, self._auth_advice(), self._sent_key)
            done = False
            for text in _reply_lines(resp, self._chat_url()):
                if not text.startswith(("data:", "{")):
                    continue   # skip "event:" lines and blank separators
                text = text.removeprefix("data:").strip()
                if not text or text == "[DONE]":
                    continue
                try:
                    evt = _json.loads(text)
                except Exception:
                    continue
                etype = evt.get("type")
                if evt.get("error"):
                    raise self._reported_error(evt["error"])
                if etype == "message":
                    # A server that does not stream sends the whole message at once.
                    done = True
                    if whole := self._parse_anthropic_response(evt):
                        yield whole
                    break
                if etype == "message_start":
                    usage = (evt.get("message") or {}).get("usage") or {}
                    in_tok = usage.get("input_tokens", 0)
                elif etype == "content_block_start":
                    block = evt.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        _tc_buf[evt.get("index", 0)] = {
                            "name": block.get("name", ""), "arguments": ""
                        }
                elif etype == "content_block_delta":
                    delta = evt.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        piece = delta.get("text") or ""
                        if piece:
                            yield piece
                    elif delta.get("type") == "input_json_delta":
                        idx = evt.get("index", 0)
                        _tc_buf.setdefault(idx, {"name": "", "arguments": ""})
                        _tc_buf[idx]["arguments"] += delta.get("partial_json", "")
                elif etype == "message_delta":
                    stop = (evt.get("delta") or {}).get("stop_reason")
                    if stop:
                        self.last_finish_reason = _anthropic_finish(stop)
                    usage = evt.get("usage") or {}
                    out_tok = usage.get("output_tokens", 0)
                    self._last_usage = {
                        "prompt_tokens":     in_tok,
                        "completion_tokens": out_tok,
                        "total_tokens":      in_tok + out_tok,
                    }
                elif etype == "message_stop":
                    done = True
                    break

        if not done and not self.last_finish_reason:
            raise _incomplete_reply(self._chat_url())
        flushed = self._flush_tool_calls_as_xml(_tc_buf)
        if flushed is not None:
            yield flushed


# ------------------------------------------------------------------ #
#  Convenience constructors
# ------------------------------------------------------------------ #

def make_localm_backend(model: str, port: int = 8642, *, host: str = "",
                        api_key: str = "", **kw) -> HTTPBackend:
    """Backend for a local ``localm serve``. The bearer key resolves to *api_key*
    if given, else the owner key this install has configured (env var, else
    the persisted ``auth.key`` - ``auth.get_api_key()``), else ``"localm"``
    (open-mode servers accept any non-empty string). A hardcoded ``"localm"``
    would 401 against a ``require_auth`` server, and checking only
    ``$LOCALM_API_KEY`` without ``auth.key`` would 401 every
    ``localcoder --no-server`` attach on a server keyed via
    ``localm key generate``."""
    from localm.auth import get_api_key
    from localm.bindhost import self_connect_host, url_host
    key = api_key or get_api_key() or "localm"
    # *host* is the address the target server BOUND. Blank keeps the IPv4
    # loopback every pre-IPv6 caller expects; an IPv6-bound server needs its
    # own loopback, since it is not listening on 127.0.0.1 at all.
    _h = url_host(self_connect_host(host)) if host else "127.0.0.1"
    return HTTPBackend(f"http://{_h}:{port}/v1", model, api_key=key,
                       localm_server=True, **kw)


OPENAI_BASE_URL = providers.PROVIDERS["openai"].base_url
ANTHROPIC_BASE_URL = providers.PROVIDERS["anthropic"].base_url


def _provider_key(name: str, api_key) -> str | Callable[[], str]:
    """*api_key*, or with None the provider's environment variable as it is."""
    if api_key is not None:
        return api_key
    from localm.model_source_credentials import env_name
    return os.environ.get(env_name(providers.PROVIDERS[name].credential_key), "")


def make_openai_backend(model: Optional[str] = None, *,
                        api_key: str | Callable[[], str] | None = None,
                        native_tools: bool = True, **kw) -> HTTPBackend:
    """OpenAI backend. Subject to the off-machine gate (see HTTPBackend).

    *model* None is the provider's default model. *api_key* is the key or a
    function returning it (``providers.saved_key``); None reads
    ``OPENAI_API_KEY``."""
    provider = providers.PROVIDERS["openai"]
    return HTTPBackend(provider.base_url, model or provider.default_model,
                       api_key=_provider_key("openai", api_key),
                       native_tools=native_tools, **kw)


def make_anthropic_backend(model: Optional[str] = None, *,
                           api_key: str | Callable[[], str] | None = None,
                           native_tools: bool = True, **kw) -> HTTPBackend:
    """
    Anthropic Messages API backend.

    Posts to the provider's ``/messages`` with an ``x-api-key`` header and an
    ``anthropic-version`` header (NOT a Bearer ``Authorization`` header against
    ``/chat/completions``). The OpenAI-style message list is translated to the
    Messages request/response shape in HTTPBackend.

    *model* None is the provider's default model. *api_key* is the key or a
    function returning it (``providers.saved_key``); None reads
    ``ANTHROPIC_API_KEY``.
    """
    provider = providers.PROVIDERS["anthropic"]
    return HTTPBackend(
        provider.base_url,
        model or provider.default_model,
        api_key=_provider_key("anthropic", api_key),
        anthropic=True,
        native_tools=native_tools,
        **kw,
    )
