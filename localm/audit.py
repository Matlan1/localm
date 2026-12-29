# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Session audit log and session-mode control for localm.

Session modes (apply to EVERY surface: terminal chat, API server, web GUI,
and the coder agent)
--------------------------------------------------------------------------
privacy (default for every surface except the coder)
    Nothing is written to disk automatically - no audit trail, no
    transcripts, no checkpoints, no generation sidecars.  Anything that
    would leave a trace must be explicitly toggled (e.g. /save, /export,
    --debug).

log
    A JSONL audit trail is appended to
    ``<data dir>/sessions/<YYYY-MM-DD_HHMMSS>_<pid>_<session_id>_<label>.jsonl``
    for every session.  One event per line:
    ``{"t": unix_ms, "turn": int, "type": str, "session": str, "data": any}``

full (default for the coder)
    Everything in ``log`` mode, plus a human-readable Markdown transcript:
    - coder:  ``.localcoder/sessions/<ts>.md`` in the project (agent.close())
    - chat:   ``<data dir>/sessions/<ts>_<pid>_<session_id>_chat.md``
    - server: ``<data dir>/sessions/<ts>_<pid>_<session_id>_server.md`` (per-exchange append)

Mode resolution (``effective_mode(surface)``)
---------------------------------------------
    coder:   --mode flag > .localcoder/config.toml > config "coder_mode"
             > config "mode" when stored in config.json > full
    chat:    --mode flag > config "chat_mode" > config "mode" > privacy
    server:  --mode flag > config "mode" > privacy

The server records a request to its chat routes under the most private of the
server mode, the chat or coder mode when the request's ``X-Client-Id`` is
``chat`` or ``coder``, and the mode in its ``X-Localm-Session-Mode`` header
(see :class:`CallerRecorder`).

CLI ``--mode`` flags set the ``LOCALM_MODE`` env var so the processes localm
launches itself (a model server, an MCP server) inherit the override; the
coder's project commands (tests, shell, hooks) run without it.  A chat REPL or coder session keeps the mode it started
with (its JSONL file is opened at startup).  The server follows a change to
the config at once through :class:`SessionRecorder`: the next recorded
exchange goes to files opened for the new mode, or to none in privacy mode.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import threading
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union

from localm import mgmt_events as _mgmt_events
from localm.debuglog import logger
from localm.jsonl import dumps_line


# ---------------------------------------------------------------------------
#  SessionMode
# ---------------------------------------------------------------------------

class SessionMode(str, Enum):
    """Controls what localm persists automatically during a session."""
    PRIVACY = "privacy"   # nothing written automatically
    LOG     = "log"       # JSONL audit trail to <data dir>/sessions/
    FULL    = "full"      # JSONL + markdown transcript


_VALID_MODES = {m.value for m in SessionMode}

# Env var carrying an explicit --mode override; inherited by child processes
MODE_ENV_VAR = "LOCALM_MODE"


def parse_mode(value: str) -> SessionMode:
    """Convert a string to a SessionMode, raising ValueError on bad input."""
    v = value.strip().lower()
    if v not in _VALID_MODES:
        raise ValueError(
            f"Unknown session mode '{value}'. "
            f"Choose from: {', '.join(sorted(_VALID_MODES))}"
        )
    return SessionMode(v)


# Ordinal by how much a mode writes: PRIVACY writes nothing, FULL writes the
# most. Lower rank = more private.
_MODE_RANK = {SessionMode.PRIVACY: 0, SessionMode.LOG: 1, SessionMode.FULL: 2}


def mode_at_least_as_private(candidate: SessionMode, floor: SessionMode) -> bool:
    """True if *candidate* writes no more than *floor* would."""
    return _MODE_RANK[candidate] <= _MODE_RANK[floor]


def most_private(*modes: SessionMode) -> SessionMode:
    """The mode among *modes* that writes the least. Needs at least one."""
    return min(modes, key=_MODE_RANK.__getitem__)


# ---------------------------------------------------------------------------
#  Active coder session mode registry
# ---------------------------------------------------------------------------
#
# debug_content_enabled() (localm.debuglog) gates raw chat content on
# effective_mode(surface) for each surface, called with NO cwd. The coder
# generation path it guards is surface-agnostic (shared with chat/server) and
# has no project directory to pass through, so a project's own
# .localcoder/config.toml privacy pin - visible only when cwd is given - is
# invisible to that gate. A coder session already resolves its own mode WITH
# cwd (plug.py's create_session; the CLI reads the same file itself), so it
# publishes that result here instead of the gate re-deriving it blind.

_active_coder_privacy_lock = threading.Lock()
_active_coder_privacy_count = 0
_shared_coder_privacy = None
_inherited_coder_privacy = None


def _publish_shared_count_locked() -> None:
    """Mirror the count into the cross-process value. Caller holds the lock."""
    if _shared_coder_privacy is not None:
        _shared_coder_privacy.value = _active_coder_privacy_count


def _publish_shared_count() -> None:
    with _active_coder_privacy_lock:
        _publish_shared_count_locked()


def register_coder_session_mode(mode: SessionMode) -> None:
    """Record that a coder session with this cwd-resolved *mode* has started."""
    global _active_coder_privacy_count
    if mode == SessionMode.PRIVACY:
        with _active_coder_privacy_lock:
            _active_coder_privacy_count += 1
            _publish_shared_count_locked()


def unregister_coder_session_mode(mode: SessionMode) -> None:
    """Undo register_coder_session_mode for a session that is closing."""
    global _active_coder_privacy_count
    if mode == SessionMode.PRIVACY:
        with _active_coder_privacy_lock:
            _active_coder_privacy_count = max(0, _active_coder_privacy_count - 1)
            _publish_shared_count_locked()


def shared_coder_privacy_value():
    """The cross-process mirror of the privacy count, created on first use, to be
    passed as an argument when spawning a worker child (spawn-context shared
    memory can only be handed over that way). The parent's count stays
    authoritative; register/unregister keep this value current for the life of
    the process. Lock-free on purpose: a child killed mid-read cannot leave it
    held."""
    global _shared_coder_privacy
    with _active_coder_privacy_lock:
        if _shared_coder_privacy is None:
            from multiprocessing.context import SpawnContext
            _shared_coder_privacy = SpawnContext().Value(
                "i", _active_coder_privacy_count, lock=False)
        return _shared_coder_privacy


def adopt_shared_coder_privacy(value) -> None:
    """Child side of :func:`shared_coder_privacy_value`: make
    :func:`any_coder_session_is_privacy` follow the parent's count. *value* is
    the object the parent passed at spawn."""
    global _inherited_coder_privacy
    _inherited_coder_privacy = value


def any_coder_session_is_privacy() -> bool:
    """True while at least one coder session is running in PRIVACY mode,
    including one pinned there only by its project's .localcoder/config.toml,
    or while a :func:`request_privacy` block is open.
    In a worker child this follows the parent's count; an unreadable shared
    value counts as privacy."""
    if _active_coder_privacy_count > 0:
        return True
    inherited = _inherited_coder_privacy
    if inherited is None:
        return False
    try:
        return inherited.value > 0
    except Exception:   # noqa: BLE001 - an unreadable count must fail closed
        return True


_REQUEST_PRIVACY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "localm_request_privacy", default=False)
_CHAT_KEPT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "localm_chat_kept", default=False)


@contextlib.contextmanager
def request_privacy(private: bool = True, *, chat_kept: bool = False):
    """Mark the work done inside this block, in this thread or task, as part of
    a request whose own session mode is privacy when *private* is true; a false
    *private* changes nothing. While such a block is open,
    :func:`request_is_privacy` is True inside it and
    :func:`any_coder_session_is_privacy` is True process-wide and in the worker
    children that follow the count. *chat_kept* says that the request is a chat
    whose own mode keeps it, so only the server's record is private
    (:func:`request_chat_is_kept`)."""
    if not private:
        yield
        return
    token = _REQUEST_PRIVACY.set(True)
    kept = _CHAT_KEPT.set(chat_kept)
    register_coder_session_mode(SessionMode.PRIVACY)
    try:
        yield
    finally:
        unregister_coder_session_mode(SessionMode.PRIVACY)
        _CHAT_KEPT.reset(kept)
        _REQUEST_PRIVACY.reset(token)


def request_is_privacy() -> bool:
    """True inside a :func:`request_privacy` block, in the thread or task that
    entered it and in work started through :func:`carry_request_privacy`."""
    return _REQUEST_PRIVACY.get()


def request_chat_is_kept() -> bool:
    """True inside a :func:`request_privacy` block opened with *chat_kept*, and in
    work started from it through :func:`carry_request_privacy`."""
    return _CHAT_KEPT.get()


def privacy_headers(private: bool) -> dict:
    """The headers a request to this server's own API sends so the server
    handles it in privacy mode: ``{SESSION_MODE_HEADER: "privacy"}`` when
    *private*, else an empty dict."""
    return {SESSION_MODE_HEADER: SessionMode.PRIVACY.value} if private else {}


def request_privacy_headers() -> dict:
    """:func:`privacy_headers` for the current work: privacy inside a
    :func:`request_privacy` block."""
    return privacy_headers(request_is_privacy())


def carry_request_privacy(fn):
    """*fn* for another thread (``threading.Thread``, ``run_in_executor``):
    when called from inside a :func:`request_privacy` block, the returned
    callable runs *fn* inside a block of its own, whichever thread runs it and
    whether or not the caller's block has ended by then. Outside one it is *fn*
    itself."""
    if not request_is_privacy():
        return fn
    kept = request_chat_is_kept()

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with request_privacy(True, chat_kept=kept):
            return fn(*args, **kwargs)
    return run


def project_mode(cwd) -> Optional[SessionMode]:
    """The mode the project's ``.localcoder/config.toml`` above *cwd* pins, or
    None when it pins none. A project config that exists but cannot be read or
    parsed, or a project directory that cannot be searched for one, resolves to
    privacy."""
    from localm.plugins.coder.project_config import (
        ProjectConfigUnreadable,
        load_project_config,
    )
    try:
        pmode = load_project_config(Path(cwd)).get("mode")
    except ProjectConfigUnreadable:
        return SessionMode.PRIVACY
    except Exception as e:
        logger.warning("could not look for a project config under %s (%s); "
                       "using privacy mode", cwd, e)
        return SessionMode.PRIVACY
    if isinstance(pmode, str) and pmode.strip().lower() in _VALID_MODES:
        return SessionMode(pmode.strip().lower())
    return None


_warned_unreadable_config = False


def effective_mode(surface: str, cwd=None) -> SessionMode:
    """
    Resolve the active session mode for *surface* ("chat" | "coder" | "server").

    Precedence: LOCALM_MODE env (set by --mode flags) > (coder only, when *cwd* is
    given) a project-local ``.localcoder/config.toml`` ``mode`` > per-surface
    config key ("chat_mode" / "coder_mode") > global config "mode" >
    :func:`default_mode`. For the coder the global "mode" counts only when it is
    stored in config.json, so the coder runs in full mode until somebody sets
    one. Invalid values fall through to the next level rather than crashing.
    With *cwd*, a project config that exists but cannot be read or parsed, or a
    project directory that cannot be searched for one, resolves to privacy, and
    so does a config.json that cannot be read.
    """
    env = os.environ.get(MODE_ENV_VAR, "").strip().lower()
    if env in _VALID_MODES:
        return SessionMode(env)

    # A project-local .localcoder/config.toml mode overrides the global
    # coder_mode; it applies only when the caller passes cwd.
    if surface == "coder" and cwd is not None:
        pinned = project_mode(cwd)
        if pinned is not None:
            return pinned

    try:
        from localm.config import load_config, load_config_checked
        cfg = load_config()
        read_ok = load_config_checked()[1]
    except Exception:
        return SessionMode.PRIVACY
    if not read_ok:
        global _warned_unreadable_config
        if not _warned_unreadable_config:
            _warned_unreadable_config = True
            logger.warning(
                "config.json is present but unreadable; session mode is "
                "privacy (nothing is recorded) until it can be read")
        return SessionMode.PRIVACY

    if surface in ("chat", "coder"):
        per = cfg.get(f"{surface}_mode")
        if isinstance(per, str) and per.strip().lower() in _VALID_MODES:
            return SessionMode(per.strip().lower())

    if surface in _OWN_DEFAULT_MODE:
        try:
            from localm.config import config_keys_stored_checked
            stored, keys_ok = config_keys_stored_checked()
        except Exception as e:
            logger.warning("could not tell whether a session mode was chosen "
                           "(%s); the %s uses privacy mode", e, surface)
            return SessionMode.PRIVACY
        if not keys_ok:
            return SessionMode.PRIVACY
        if "mode" not in stored:
            return _OWN_DEFAULT_MODE[surface]

    glob = cfg.get("mode")
    if isinstance(glob, str) and glob.strip().lower() in _VALID_MODES:
        return SessionMode(glob.strip().lower())

    return SessionMode.PRIVACY


# The mode a surface runs in when no setting names one for it, for the surfaces
# whose default differs from the global ``mode`` default. The global ``mode``
# applies to such a surface only once somebody set it
# (``config_keys_stored_checked``).
_OWN_DEFAULT_MODE = {"coder": SessionMode.FULL}


CHOSEN_BY_ENV = "env"
CHOSEN_BY_CONFIG = "config"
CHOSEN_UNREADABLE = "unreadable"


def chosen_modes() -> dict:
    """The session mode somebody chose that this process applies to each of
    "server", "chat" and "coder", as ``{surface: (SessionMode, source)}``:

    - ``LOCALM_MODE`` naming a mode: that mode for every surface, source
      ``CHOSEN_BY_ENV``.
    - Otherwise each surface whose own key ("chat_mode", "coder_mode") or the
      global "mode" is stored in config.json, resolved by :func:`effective_mode`,
      source ``CHOSEN_BY_CONFIG``.
    - config.json, or its stored keys, cannot be read: privacy for every
      surface, source ``CHOSEN_UNREADABLE``.

    A surface nobody chose a mode for is left out. Never raises."""
    surfaces = ("server", "chat", "coder")
    env = os.environ.get(MODE_ENV_VAR, "").strip().lower()
    if env in _VALID_MODES:
        return {s: (SessionMode(env), CHOSEN_BY_ENV) for s in surfaces}
    unreadable = {s: (SessionMode.PRIVACY, CHOSEN_UNREADABLE) for s in surfaces}
    try:
        from localm.config import config_keys_stored_checked
        stored, ok = config_keys_stored_checked()
        if not ok:
            return unreadable
        own = {"server": "mode", "chat": "chat_mode", "coder": "coder_mode"}
        return {s: (effective_mode(s), CHOSEN_BY_CONFIG) for s in surfaces
                if own[s] in stored or "mode" in stored}
    except Exception:   # noqa: BLE001 - an unanswerable choice must fail closed
        return unreadable


def default_mode(surface: str) -> SessionMode:
    """The mode *surface* runs in when neither ``--mode``, a project, its own
    setting nor a chosen global ``mode`` names one."""
    return _OWN_DEFAULT_MODE.get(surface, SessionMode.PRIVACY)


def limited_chat_mode(server_mode: SessionMode) -> SessionMode:
    """The mode a limited key's chats are kept under, *server_mode* being the running
    server's: the chat store goes by the chat mode for every caller, but the server
    logs such a key's chats by its own mode, so they are private only when both are."""
    mode = effective_mode("chat")
    return server_mode if mode == SessionMode.PRIVACY else mode


def automatic_write_allowed(surface: str, cwd=None) -> bool:
    """
    True when localm may write conversation-derived data to disk on its own for
    *surface* ("chat" | "coder" | "server"), resolved fresh from
    :func:`effective_mode`. False in privacy mode and whenever the mode cannot be
    resolved. Never raises.

    The one question every automatic writer asks, the management-event log
    included. Explicit user-requested exports are not automatic writes and do not
    ask it.
    """
    try:
        return effective_mode(surface, cwd=cwd) != SessionMode.PRIVACY
    except Exception:   # noqa: BLE001 - an unresolvable mode must fail closed
        return False


def mode_writes(mode) -> bool:
    """:func:`automatic_write_allowed` for a session that runs already, by its own
    *mode* (a :class:`SessionMode` or its value). An unknown mode writes nothing."""
    try:
        return SessionMode(mode) != SessionMode.PRIVACY
    except ValueError:
        return False


PRIVACY_KEEP_KINDS = ("media",)


def privacy_keeps(kind: str) -> bool:
    """True when the ``privacy_keep`` setting lists *kind* (one of
    :data:`PRIVACY_KEEP_KINDS`): privacy mode keeps that kind of data. False when
    it does not, and when the setting cannot be read. Never raises."""
    try:
        from localm.config import load_config_checked
        cfg, read_ok = load_config_checked()
        kept = cfg.get("privacy_keep")
        return (read_ok and isinstance(kept, list)
                and kind in PRIVACY_KEEP_KINDS and kind in kept)
    except Exception:   # noqa: BLE001 - an unreadable setting must fail closed
        return False


_mgmt_events.set_write_gate(lambda: automatic_write_allowed("server"))


_MODE_PERSISTENCE = {SessionMode.PRIVACY: 0, SessionMode.LOG: 1,
                     SessionMode.FULL: 2}


def effective_unattended_mode(surface: str, cwd=None) -> SessionMode:
    """
    Resolve the session mode for an unattended run of *surface* in *cwd*.

    Like :func:`effective_mode`, except a project-local ``.localcoder/config.toml``
    ``mode`` can only reduce what the run persists: when the project's mode would
    persist more than the mode resolved without the project file, the
    project-less mode applies and a WARNING says the project's mode was ignored.
    """
    resolved = effective_mode(surface, cwd=cwd)
    if cwd is None:
        return resolved
    baseline = effective_mode(surface)
    if _MODE_PERSISTENCE[resolved] > _MODE_PERSISTENCE[baseline]:
        logger.warning(
            "the project config under %s sets mode %r for an unattended %s run, "
            "which would persist more than the configured mode %r; using %r",
            cwd, resolved.value, surface, baseline.value, baseline.value)
        return baseline
    return resolved


def diagnostics_allowed(*, private_request: bool = False) -> bool:
    """Whether localm may write an AUTOMATIC diagnostic trace right now.

    True in the log and full session modes, and in privacy mode only when the
    user opted into keeping diagnostics (config ``keep_diagnostics`` or the
    ``LOCALM_KEEP_DIAGNOSTICS`` env). Without that opt-in it is also False
    inside a :func:`request_privacy` block, and when *private_request* is true
    (the answer for work of such a request, asked from outside its block).
    False when the mode or the config cannot be resolved. Never raises.
    """
    try:
        from localm.config import keep_diagnostics_enabled
        if keep_diagnostics_enabled():
            return True
    except Exception:
        pass
    if private_request or request_is_privacy():
        return False
    try:
        return effective_mode("server") != SessionMode.PRIVACY
    except Exception:
        return False


# ---------------------------------------------------------------------------
#  NullAuditLog  (privacy mode - no-op)
# ---------------------------------------------------------------------------

class NullAuditLog:
    """
    Drop-in replacement for AuditLog that writes nothing to disk.

    Every method is a silent no-op so calling code is identical regardless
    of the active session mode.
    """

    @property
    def path(self) -> Path | None:
        return None

    def set_turn(self, turn: int) -> None:
        pass

    def user(self, content: str, mark: str = "", again: bool = False,
             learn: bool | None = None, page: bool = False, coder: bool = False) -> None:
        pass

    def localm(self, content: str) -> None:
        pass

    def llm(self, content: str, tokens: int = 0, reasoning: str = "",
            page: bool = False, coder: bool = False) -> None:
        pass

    def tool_call(self, name: str, args: dict) -> None:
        pass

    def tool_result(self, name: str, ok: bool, summary: str) -> None:
        pass

    def notice(self, kind: str, message: str) -> None:
        pass

    def episodes_recalled(self, episodes: list) -> None:
        pass

    def reopen(self) -> None:
        pass

    def close(self, end_record: bool = True) -> None:
        pass


# ---------------------------------------------------------------------------
#  AuditLog  (log + full modes - JSONL writer)
# ---------------------------------------------------------------------------

# Module-level so tests can patch it (e.g. patch("localm.audit._SESSIONS_DIR"))
from localm.config import HOME_DIR as _HOME_DIR

_SESSIONS_DIR = _HOME_DIR / "sessions"


def _sessions_dir() -> Path:
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    return _SESSIONS_DIR


def memory_learns() -> bool:
    """Whether the memory learns from conversations by itself now; False when the settings
    cannot be read."""
    from localm.config import load_config_checked
    try:
        cfg, readable = load_config_checked()
    except Exception as e:
        logger.debug("memory: the settings cannot be read now: %s", e)
        cfg, readable = {}, False
    if not readable:
        logger.warning("memory: the settings cannot be read, so a message is not learned from by itself")
        return False
    return bool(cfg.get("memory_enabled", True) and cfg.get("memory_auto_consolidate", True))


class AuditLog:
    """
    Append-only JSONL session log.

    Each line is a self-contained JSON object:
    {"t": <unix_ms>, "turn": <int>, "type": <str>, "data": <any>}

    Used in ``log`` and ``full`` modes.  In ``privacy`` mode, a
    ``NullAuditLog`` is used instead.
    """

    def __init__(self, label: str = "", session_id: str = "") -> None:
        ts = time.strftime("%Y-%m-%d_%H%M%S")
        pid = os.getpid()
        # Falls back to a freshly minted id when the caller passes none.
        self._session_id = session_id or uuid.uuid4().hex[:8]
        suffix = f"_{label}" if label else ""
        filename = f"{ts}_{pid}_{self._session_id}{suffix}.jsonl"
        self._path = _sessions_dir() / filename
        self._turn = 0
        self._warned_write_fail = False  # warn once, not per line, on write failure
        self._close_lock = threading.Lock()
        self._close_started = False
        self._fh = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
        self._write("system", {"msg": "session started"})

    @property
    def path(self) -> Path:
        return self._path

    @property
    def session_id(self) -> str:
        return self._session_id

    def set_turn(self, turn: int) -> None:
        self._turn = turn

    def user(self, content: str, mark: str = "", again: bool = False,
             learn: bool | None = None, page: bool = False, coder: bool = False) -> None:
        """Record what the user wrote. *mark* (``memory.position.mark``) is what the memory
        knows the whole turn by, and *again* says that it was sent before. *learn* is what
        :func:`memory_learns` said when the message came; None asks it now. *page*: it came
        from another program's web page, and *coder*: the coding agent sent it, whose own log
        holds what the user typed. No memory reads either."""
        learn = memory_learns() if learn is None else learn
        self._write("user", {"content": content[:2000], **({"mark": mark} if mark else {}),
                             **({"again": True} if again else {}),
                             **({} if learn else {"learn": False}),
                             **({"page": True} if page else {}), **({"coder": True} if coder else {})})

    def localm(self, content: str) -> None:
        """Record what LocaLM itself told the model beside what the user wrote."""
        self._write("localm", {"content": content[:2000]})

    def llm(self, content: str, tokens: int = 0, reasoning: str = "",
            page: bool = False, coder: bool = False) -> None:
        """Record one LLM turn. ``reasoning`` (the separated
        ``reasoning_content``, when the caller's backend/consumer provides it) is
        stored in its OWN field, never appended to ``content``, so the
        visible-answer field stays exactly what was shown or resent. *page* and *coder*: as
        in :meth:`user`, for the answer to it."""
        self._write("llm", {
            "content": content[:2000],
            "reasoning": reasoning[:2000] if reasoning else "",
            "tokens": tokens,
            **({"page": True} if page else {}), **({"coder": True} if coder else {}),
        })

    def tool_call(self, name: str, args: dict) -> None:
        safe_args = {k: (str(v)[:200] if isinstance(v, str) else v) for k, v in args.items()}
        self._write("tool_call", {"name": name, "args": safe_args})

    def tool_result(self, name: str, ok: bool, summary: str) -> None:
        self._write("tool_result", {"name": name, "ok": ok, "summary": summary[:200]})

    def notice(self, kind: str, message: str) -> None:
        """Record a session-level condition that is neither a turn nor a tool call
        - a self-review that crashed, a scope that does not confine shell
        execution. ``kind`` groups them for later reading."""
        self._write("notice", {"kind": kind, "message": str(message)[:500]})
    def episodes_recalled(self, episodes: list) -> None:
        """Record WHICH past lessons were injected into this session (id + the
        lesson text, which the injected prompt already carries verbatim into the
        ``localm`` entry). Makes a lesson that steered a run badly traceable
        afterwards, and gives the user the id to forget it by."""
        self._write("episodes_recalled", {"episodes": [
            {"id": str(e.get("id", ""))[:64],
             "outcome": str(e.get("outcome", ""))[:32],
             "lesson": str(e.get("lesson", ""))[:200]}
            for e in (episodes or [])]})

    def close(self, end_record: bool = True) -> None:
        """Write the "session ended" record, unless *end_record* is False, and close
        the file, once. A second close does nothing: the file is already closed, and
        writing to it would log a failed write for a trail that is complete. A write
        that fails for another reason still warns (``_write``)."""
        with self._close_lock:
            if self._close_started:
                return
            self._close_started = True
        try:
            if end_record:
                self._write("system", {"msg": "session ended"})
            self._fh.close()
        except Exception as e:
            logger.warning("AuditLog close failed: %s", e)

    def reopen(self) -> None:
        """Open the file of a closed log again and go on writing to it, after a
        "session resumed" record. Nothing when the log is not closed. Raises OSError
        when the file cannot be opened."""
        with self._close_lock:
            if not self._close_started:
                return
            self._fh = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
            self._close_started = False
        self._write("system", {"msg": "session resumed"})

    def _write(self, event_type: str, data: Any) -> None:
        try:
            record = {
                "t":       int(time.time() * 1000),
                "turn":    self._turn,
                "type":    event_type,
                "session": self._session_id,
                "data":    data,
            }
            self._fh.write(dumps_line(record) + "\n")
            self._fh.flush()
        except Exception as e:
            # Never crash the host over logging; warn once so a disk-full or
            # permission failure does not truncate the trail with no signal.
            if not self._warned_write_fail:
                self._warned_write_fail = True
                logger.warning("audit log write failed: %s; trail may be incomplete", e)


# ---------------------------------------------------------------------------
#  MarkdownTranscript  (full mode - chat + server surfaces)
# ---------------------------------------------------------------------------

class MarkdownTranscript:
    """
    Append-only human-readable transcript for ``full`` mode.

    The coder agent writes its own richer transcript in ``agent.close()``;
    this lightweight variant serves the chat REPL and the HTTP server,
    appending one exchange at a time (the server has no clean session end).
    """

    def __init__(self, label: str = "chat", session_id: str = "") -> None:
        ts = time.strftime("%Y-%m-%d_%H%M%S")
        pid = os.getpid()
        # Falls back to a freshly minted id when the caller passes none.
        self._session_id = session_id or uuid.uuid4().hex[:8]
        self._path = _sessions_dir() / f"{ts}_{pid}_{self._session_id}_{label}.md"
        self._wrote_header = False
        self._label = label

    @property
    def path(self) -> Path:
        return self._path

    def exchange(self, user: str, assistant: str, by: str = "You") -> None:
        """Append one user/assistant exchange; *by* names who wrote *user*. Best-effort,
        never raises.

        The model's ``<think>`` reasoning is separated from the answer and written
        to a collapsed ``<details>`` block after it, so the transcript reads as
        the conversation while still preserving the reasoning instead of dumping
        the raw tags inline."""
        from localm.textnorm import split_think
        answer, reasoning = split_think(assistant)
        try:
            with open(self._path, "a", encoding="utf-8") as fh:
                if not self._wrote_header:
                    fh.write(f"# localm {self._label} transcript - "
                             f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    self._wrote_header = True
                fh.write(f"\n## {by}\n\n{user}\n\n## Assistant\n\n{answer}\n")
                if reasoning.strip():
                    fh.write("\n<details>\n<summary>reasoning</summary>\n\n"
                             f"{reasoning.strip()}\n\n</details>\n")
        except Exception as e:
            logger.debug("MarkdownTranscript write failed: %s", e)


# ---------------------------------------------------------------------------
#  Factory
# ---------------------------------------------------------------------------

AuditLogT = Union[AuditLog, NullAuditLog]


def make_audit_log(
        mode: SessionMode, label: str = "", session_id: str = "") -> AuditLogT:
    """
    Return an appropriate audit log object for the given session mode.

    ``privacy`` → NullAuditLog (no disk writes)
    ``log``     → AuditLog (JSONL in <data dir>/sessions/)
    ``full``    → AuditLog (JSONL; markdown is the caller's concern)

    ``session_id``, when the caller has one, is threaded into the AuditLog's
    filename and every record it writes (see AuditLog.__init__).
    """
    if mode == SessionMode.PRIVACY:
        return NullAuditLog()
    return AuditLog(label=label, session_id=session_id)


def make_transcript(mode: SessionMode, label: str = "chat",
                    session_id: str = "") -> Optional[MarkdownTranscript]:
    """MarkdownTranscript in ``full`` mode, else None. *session_id* names the
    file like the audit log's, so the pair of a session can be matched."""
    if mode == SessionMode.FULL:
        return MarkdownTranscript(label=label, session_id=session_id)
    return None


def make_session_recording(
        mode: SessionMode, label: str = "chat"
) -> tuple[AuditLogT, Optional[MarkdownTranscript]]:
    """The audit log and transcript of ONE session for *mode*, carrying the same
    session id in both file names."""
    audit = make_audit_log(mode, label=label)
    return audit, make_transcript(mode, label=label,
                                  session_id=getattr(audit, "session_id", ""))


class SessionRecorder:
    """The audit log and transcript of a long-running surface (the server),
    kept in step with the session mode the config names now.

    :meth:`current` resolves ``effective_mode(surface)`` on every call and,
    when it differs from the mode in force, switches: to privacy, the audit log
    is closed without writing to it and nothing is recorded; from privacy, a new
    audit log is opened;
    between log and full, the same audit log stays open and only the transcript
    is added (full) or dropped (log). Nothing is recorded under a mode the user
    has left.

    If a new audit log cannot be opened (privacy to log or full), privacy stays
    in force and is reported, the failure is logged once per target mode at
    WARNING, and the next call tries again.

    After :meth:`close`, :meth:`current` returns a NullAuditLog, no transcript
    and privacy mode, and logs one WARNING if the config then names log or full,
    until :meth:`reopen`. Thread-safe.
    """

    def __init__(self, surface: str = "server", label: str = "server") -> None:
        self._surface = surface
        self._label = label
        self._lock = threading.Lock()
        self._closed = False
        self._warned_closed = False
        self._failed_mode: Optional[SessionMode] = None
        self._mode = effective_mode(surface)
        self._audit, self._transcript = make_session_recording(
            self._mode, label=label)
        self._kept: tuple = (self._audit, self._transcript)

    def current(self) -> tuple[AuditLogT, Optional[MarkdownTranscript], SessionMode]:
        """``(audit, transcript, mode)`` for the mode in force now. Never raises
        for a mode switch that fails to open its files (see the class doc)."""
        old: Optional[AuditLogT] = None
        with self._lock:
            wanted = effective_mode(self._surface)
            if self._closed:
                if wanted != SessionMode.PRIVACY and not self._warned_closed:
                    self._warned_closed = True
                    logger.warning("session recording is closed; the configured "
                                   "%s mode records nothing in this process",
                                   wanted.value)
                return self._audit, None, SessionMode.PRIVACY
            if wanted == self._mode:
                return self._audit, self._transcript, self._mode
            try:
                if wanted == SessionMode.PRIVACY:
                    audit: AuditLogT = NullAuditLog()
                    transcript = None
                elif self._mode == SessionMode.PRIVACY:
                    audit, transcript = make_session_recording(
                        wanted, label=self._label)
                else:
                    audit = self._audit
                    transcript = make_transcript(
                        wanted, label=self._label,
                        session_id=getattr(audit, "session_id", ""))
            except OSError as e:
                if self._failed_mode != wanted:
                    self._failed_mode = wanted
                    logger.warning("session mode %s could not take effect, still "
                                   "recording as %s: %s", wanted.value,
                                   self._mode.value, e)
                return self._audit, self._transcript, self._mode
            if audit is not self._audit:
                old = self._audit
            self._audit, self._transcript, self._mode = audit, transcript, wanted
            self._failed_mode = None
            result = (audit, transcript, wanted)
        if old is not None:
            old.close(end_record=result[2] != SessionMode.PRIVACY)
        return result

    @property
    def mode(self) -> SessionMode:
        """The session mode in force now (see :meth:`current`)."""
        return self.current()[2]

    def close(self) -> None:
        """Close the open audit log; later :meth:`current` calls record nothing.
        The log gets its "session ended" record unless the config names privacy
        mode."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            old = self._audit
            self._kept = (self._audit, self._transcript)
            self._audit, self._transcript = NullAuditLog(), None
        old.close(end_record=effective_mode(self._surface) != SessionMode.PRIVACY)

    def reopen(self) -> None:
        """Record again after :meth:`close`, in the same audit log and transcript.
        Nothing when the recorder is not closed. When the config now names privacy
        mode, or the audit log file cannot be opened, nothing is written and privacy
        mode is in force until a later :meth:`current` opens a new log. Never
        raises."""
        with self._lock:
            if not self._closed:
                return
            audit, transcript = self._kept
            usable = effective_mode(self._surface) != SessionMode.PRIVACY
            if usable:
                try:
                    audit.reopen()
                except OSError as e:
                    logger.warning("the audit log could not be opened again: %s", e)
                    usable = False
            if not usable:
                audit, transcript, self._mode = NullAuditLog(), None, SessionMode.PRIVACY
            self._audit, self._transcript = audit, transcript
            self._closed = self._warned_closed = False

    def for_caller(self, client_id: Optional[str] = None,
                   caller_mode: Optional[str] = None, *,
                   other_page: bool = False, coder: bool = False) -> CallerRecorder:
        """This recorder as seen by one request; see :class:`CallerRecorder`."""
        return CallerRecorder(self, client_id, caller_mode, other_page=other_page, coder=coder)


# Request headers a caller of the server's chat routes uses to name its surface
# and its own resolved session mode.
CLIENT_ID_HEADER = "X-Client-Id"
SESSION_MODE_HEADER = "X-Localm-Session-Mode"
# Set on a chat that one localm passes on to another for a page that
# http_server.other_page names.
OTHER_PAGE_HEADER = "X-Localm-Other-Page"

# X-Client-Id values that name a surface with its own persistence override.
_CALLER_SURFACES = ("chat", "coder")


def caller_cap(client_id: Optional[str] = None,
               caller_mode: Optional[str] = None) -> Optional[SessionMode]:
    """The most private of a caller's surface mode (``effective_mode("chat")`` or
    ``effective_mode("coder")`` when *client_id* is ``"chat"`` or ``"coder"``) and
    *caller_mode*, the session mode the caller resolved for itself; None when
    neither applies. An empty or absent *caller_mode* adds no cap; an unknown one
    caps at ``privacy``."""
    caps = []
    cid = (client_id or "").strip().lower()
    if cid in _CALLER_SURFACES:
        caps.append(effective_mode(cid))
    asserted = (caller_mode or "").strip()
    if asserted:
        try:
            caps.append(parse_mode(asserted))
        except ValueError:
            caps.append(SessionMode.PRIVACY)
    return most_private(*caps) if caps else None


def caller_is_recorded(client_id: Optional[str] = None,
                       caller_mode: Optional[str] = None) -> bool:
    """True when the caller's own limit (:func:`caller_cap`) is a mode that writes
    to disk. False when it is privacy, when the caller has none, and when it
    cannot be resolved. Never raises."""
    try:
        cap = caller_cap(client_id, caller_mode)
    except Exception:   # noqa: BLE001 - an unresolvable mode must fail closed
        return False
    return cap is not None and cap != SessionMode.PRIVACY


class CallerRecorder:
    """A :class:`SessionRecorder` capped for one caller's traffic.

    :meth:`current` returns the recorder's files, limited to the most private of
    the server's mode, the caller's surface mode (``effective_mode("chat")`` or
    ``effective_mode("coder")`` when *client_id* is ``"chat"`` or ``"coder"``)
    and *caller_mode*, the session mode the caller resolved for itself. All are
    resolved on every call. A cap of ``log`` drops the transcript; ``privacy``
    drops both. An empty or absent *caller_mode* adds no cap; an unknown one caps
    at ``privacy``. The result is never less private than the server's mode.
    ``other_page`` says that the request comes from another program's web page, ``coder``
    that the coding agent sent it.
    """

    def __init__(self, recorder: SessionRecorder, client_id: Optional[str] = None,
                 caller_mode: Optional[str] = None, *, other_page: bool = False,
                 coder: bool = False) -> None:
        self.other_page, self.coder = other_page, coder
        self._recorder = recorder
        self._client_id = client_id
        self._caller_mode = caller_mode

    def cap(self) -> Optional[SessionMode]:
        """The caller's own limit (see :func:`caller_cap`), or None for none."""
        return caller_cap(self._client_id, self._caller_mode)

    def current(self) -> tuple[AuditLogT, Optional[MarkdownTranscript], SessionMode]:
        """``(audit, transcript, mode)`` this caller's exchange is recorded with."""
        audit, transcript, mode = self._recorder.current()
        cap = self.cap()
        if cap is None:
            return audit, transcript, mode
        mode = most_private(mode, cap)
        if mode == SessionMode.PRIVACY:
            return NullAuditLog(), None, mode
        if mode == SessionMode.LOG:
            return audit, None, mode
        return audit, transcript, mode
