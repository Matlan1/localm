# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Coder agent sessions for the GUI.

Each session owns one Agent running in a worker thread. The agent's structured
events (tokens, tool calls, results) are pushed onto a per-session queue that
the web layer drains as an SSE stream. Destructive-tool confirmations block the
agent thread until the browser answers (or a timeout rejects them).

Everything here is plain threading - no asyncio. The web layer bridges the
queue into the event loop.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import queue
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

from localm.audit import SessionMode
from localm.pathsafe import is_unc_or_device_path
from .data_guard import project_path
from .diffutil import (
    compute_multifile_diff,
    compute_search_replace_diff,
    compute_tool_diff,
    read_old_content_checked,
)
from .agent.checkpoint import STATE_FINISHED, checkpoint_state, register_live_checkpoint_ids
from .agent.persistence import drop_created_and_deleted
from .hook_trust import drop_answers
from .providers import in_payers_environment
from .run_end import end_of
from .said import words_of
from .said_paths import told
from .tools.interact import question_of
from .session_tests import KEEP_FIXING
from .turn_limit import FOR_PAGE
from .parser import results_follow, strip_calls_made
from .verify import VerifyCommand as _VerifyCommand, command_text as _verify_text

def _confirm_timeout() -> Optional[float]:
    """Seconds an approval card waits for an answer before it is rejected, or
    None to wait until it is answered or the session is stopped or closed.
    Reads the "coder_confirm_timeout" config key; 0 (the default) means wait.
    It MUST map to None: `threading.Event.wait(timeout=0)` is a non-blocking
    poll, not a block."""
    try:
        from localm.config import load_config
        val = load_config().get("coder_confirm_timeout")
    except Exception:
        from localm.debuglog import logger
        logger.warning("coder: the config could not be read for "
                       "coder_confirm_timeout; approval cards wait for an answer",
                       exc_info=True)
        return None
    if val is None:
        return None
    try:
        val = float(val)
    except (TypeError, ValueError):
        from localm.debuglog import logger
        logger.warning("coder: coder_confirm_timeout=%r is not a number; approval "
                       "cards wait for an answer", val)
        return None
    return None if val <= 0 else val

# Queue size: generous, but bounded so a disconnected client can't grow memory
# without limit. When full, oldest events are dropped (tokens are recoverable -
# the final event always carries the full text).
_QUEUE_MAX = 10_000

# The most characters one kept event of streamed text holds.
_JOINED_MAX = 2_000


def _joined_text(last: dict, event: dict) -> Optional[dict]:
    """A new event with the text of *last* and *event*, two pieces of the same
    stream, or None when they are not that or would grow past ``_JOINED_MAX``.
    Neither is changed: open streams and replays hold the same objects."""
    if event.get("type") not in ("token", "reasoning"):
        return None
    if {**last, "text": ""} != {**event, "text": ""}:
        return None
    text = f"{last['text']}{event['text']}"
    return {**event, "text": text} if len(text) <= _JOINED_MAX else None


class EventQueue(queue.Queue):
    """The events one stream has not sent yet, at most ``_QUEUE_MAX``. ``numbers``
    holds the number of each, ``lost`` says that a full queue dropped its oldest.
    *wake* is called after every put, from the thread that pushed."""

    def __init__(self, wake: Optional[Callable[[], object]] = None) -> None:
        super().__init__(maxsize=_QUEUE_MAX)
        self.numbers: collections.deque[int] = collections.deque(maxlen=_QUEUE_MAX)
        self.lost = False
        self.wake = wake

    def add(self, number: int, event: dict) -> None:
        """Put *event*, dropping the oldest one first when the queue is full."""
        if self.full():
            self.lost = True
            with contextlib.suppress(queue.Empty):
                self.get_nowait()
        self.numbers.append(number)
        self.put_nowait(event)
        if self.wake is not None:
            self.wake()

    def drain(self) -> list[tuple[int, dict]]:
        """Every event waiting, with its number."""
        out = []
        while True:
            try:
                event = self.get_nowait()
            except queue.Empty:
                self.numbers.clear()
                return out
            out.append((self.numbers.popleft(), event))

# How long a session may sit with no activity (no message, no token, no tool
# call/result) before SessionManager.reap_idle() closes it. This is cleanup for
# an abandoned session (a closed tab, a killed browser), not a working-session
# timeout: any event resets the clock.
_IDLE_REAP_SECONDS = 24 * 3600

# How long an unanswered "keep this server running?" card holds its session
# open, in seconds; None holds it until the card is answered, the job ends or
# the session is closed. None is the CLI question's own default (it waits for
# the answer however long it takes).
_JOB_CARD_HOLD_S: Optional[float] = None


def job_card_hold_s() -> Optional[float]:
    """Seconds an unanswered job card holds its session (see _JOB_CARD_HOLD_S)."""
    return _JOB_CARD_HOLD_S

# Seconds between two checks that the keystore key behind each key-created
# session is still live.
_KEY_WATCH_SECONDS = 5.0

# The longest close_all_for_exit() waits for live sessions to close.
_EXIT_CLOSE_BUDGET_S = 5.0

# The longest close_all_for_exit() then waits for the lessons the closed sessions
# are distilling. The stop's reply adds it to the time `localm stop` waits
# (exit_extra_wait_s).
_EXIT_LESSON_BUDGET_S = 3.0

# The longest a session's close waits for its stopped run to end before it
# closes the audit file (below _EXIT_CLOSE_BUDGET_S so one slow run does not
# use up the whole exit budget).
_RUN_END_WAIT_S = 3.0

# Every SessionManager created in this process, for close_all_for_exit() and
# stop_all_live_sessions().
_live_managers: weakref.WeakSet[SessionManager] = weakref.WeakSet()
_live_managers_lock = threading.Lock()

# Daemon threads stop_all_live_sessions() started to finish closing the sessions
# it removed; close_all_for_exit() waits for them within its budget.
_closing_threads: list[threading.Thread] = []


class SessionUnavailable(RuntimeError):
    """The session refused a claim: it is already busy, or it is closed.

    A DEDICATED type rather than a bare RuntimeError, so a caller can tell a
    scheduling conflict (409, retry in a moment) apart from a failed model call
    (502).
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason          # "busy" | "closed"


@dataclass
class _PendingConfirm:
    id: str
    tool: str
    args: dict
    diff: Optional[str]
    exact: bool = False
    # Whether the question has a box of its own (asks.Question.box), and whether it was chosen.
    boxed: bool = False
    always: bool = False
    answered: threading.Event = field(default_factory=threading.Event)
    approved: bool = False
    verdict: Optional[str] = None
    feedback: str = ""
    # A turn-limit question only: the turns the user gave the task (0: no limit).
    extend_by: Optional[int] = None
    # The first-time question about web search services, and the choice its
    # answer names (display.SEARCH_ALL or SEARCH_WIKIPEDIA; "" for none).
    search_offer: bool = False
    search_choice: str = ""
    # The project-checks question only: the answer (None: none yet), and whether to keep it.
    run_checks: Optional[bool] = None
    remember: bool = False

    def stop(self) -> None:
        """End the question as rejected, also when an answer to it has not been
        read yet. Caller must hold the session's ``_lock``."""
        self.approved, self.feedback = False, ""
        self.verdict = self.run_checks = None
        self.answered.set()


def _search_offer() -> dict:
    """What the first-time question about web search offers, for its card: the
    services "Allow" switches on (``id``, ``label``, ``words``), whether
    Wikipedia is among them, and that a choice is needed."""
    from localm.web_retrieval import consent, services
    offered = [services.SERVICES[i] for i in consent.ALL_NO_ACCOUNT if i in services.SERVICES]
    return {"choice_needed": True,
            "services": [{"id": s.id, "label": s.label, "words": s.words}
                         for s in offered if s.id != services.WIKIPEDIA],
            "wikipedia": services.WIKIPEDIA in consent.ALL_NO_ACCOUNT}


def format_saved_time(stamp) -> str:
    """*stamp* (an ISO time string) as local ``YYYY-MM-DD HH:MM``; "earlier"
    when absent and the text as given when it does not parse."""
    if not stamp:
        return "earlier"
    from datetime import datetime
    try:
        parsed = datetime.fromisoformat(str(stamp))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone()
        return parsed.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(stamp)


def count_turns(turns) -> str:
    """``1 turn`` or ``N turns``."""
    try:
        n = int(turns)
    except (TypeError, ValueError):
        n = 0
    return f"{n} turn" if n == 1 else f"{n} turns"


def _tool_only_recap(calls: list, malformed: int) -> str:
    """The recap row for a turn whose prose is empty but which did call tools.

    Names up to 6 distinct tools in call order, then "and N more". Returns ""
    when there is nothing to report, which the caller treats as "drop the row".
    """
    parts = []
    if calls:
        names, seen = [], set()
        for c in calls:
            name = getattr(c, "name", "") or "?"
            if name not in seen:
                seen.add(name)
                names.append(name)
        shown = names[:6]
        listed = ", ".join(shown)
        if len(names) > len(shown):
            listed += f" and {len(names) - len(shown)} more"
        parts.append(f"ran {listed}")
    if malformed:
        parts.append(f"{malformed} unreadable tool call"
                     f"{'s' if malformed != 1 else ''}")
    return f"({', '.join(parts)}, no other output)" if parts else ""


def recap_rows(messages: list, tool_names: set, schemas: Optional[dict] = None) -> list:
    """Readable feed rows summarising a saved conversation; *schemas* types the
    values of a native call as the agent read them.

    One row per user/assistant message with surviving prose, tool-call markup
    removed; of a user message what the person typed (``said.words_of``). A turn whose
    content was ENTIRELY tool calls keeps a row naming them (see
    test_recap_keeps_a_row_for_a_tool_only_turn).

    Each row is ``{"role": ..., "text": ...}``; text is capped at 4000 chars.
    """
    rows = []
    for index, m in enumerate(messages):
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        if role == "user":
            rows += [{"role": role, "text": text.strip()[:4000],
                      **({"keep_fixing": True} if content.startswith(KEEP_FIXING) else {})}
                     for text in words_of(m, content)[0] if text.strip()]
            continue
        # Same splitter as the Markdown transcript (parser.strip_calls_made):
        # it recognises every shape parse_tool_calls does, not just the XML
        # wrapper, so a persisted ```json-fenced or bare-JSON call is removed
        # here too rather than surviving into the recap as fence markers or a
        # raw JSON blob. A loosely written call that no tool results follow
        # did not run and stays in the text as written.
        calls, text, malformed = strip_calls_made(
            content, results_follow(messages, index), tool_names=tool_names, schemas=schemas)
        text = ("\n\n".join(part for part in (text.strip(), *map(question_of, calls)) if part)
                or _tool_only_recap(calls, malformed))
        if not text:
            continue
        rows.append({"role": role, "text": text[:4000]})
    return rows


def _holds_busy(refused):
    """For a method that changes the session itself: it returns *refused* while a task
    runs, and no task starts while it works; what is sent meanwhile runs after it."""
    def holds(method):
        @functools.wraps(method)
        def held(self, *args):
            with self._lock:
                if self.busy:
                    return refused
                self.busy = True
            try:
                return method(self, *args)
            finally:
                self._free()
        return held
    return holds


class CoderSession:
    """One GUI coder session: an Agent, its event queue, and its worker thread."""

    def __init__(
        self,
        cwd: Path,
        backend,
        *,
        auto_approve: bool = False,
        max_turns: int = 40,
        mode: str = "privacy",
        scope: Optional[str] = None,
        dry_run: bool = False,
        interactive_confirm: bool = False,
        patch_mode: bool = False,
        disabled_tools: Optional[frozenset] = None,
        restricted: bool = False,
        browser_enabled: bool = False,
        custom_instructions: Optional[str] = None,
        # A shell string OR an argv list, the same union the agent's verify_cmd
        # holds: auto-detection assigns a list to this very field below.
        verify: Optional[_VerifyCommand] = None,
        auto_verify: bool = True,
        verify_max_retries: int = 2,
        # WHICH model server answers this session, decided ONCE by whoever
        # built the backend and carried here rather than re-derived from the
        # backend object at the reporting site. None keeps the pre-selection
        # shape for the CLI, which builds its own backend from its own flags.
        backend_info: Optional[dict] = None,
        # The session's toolchains.LanguageContext (toolchains.session_context);
        # None resolves it from the project on first use.
        language_context=None,
        # providers.Payer: whose Claude and OpenAI keys this session may spend.
        payer=None,
        # schedules.Schedules of a session that may set up jobs, else None.
        schedules=None,
        **gen_kwargs,
    ) -> None:
        from localm.plugins.coder.agent import Agent
        from localm.plugins.coder.audit import parse_mode

        cwd = project_path(cwd)
        self.id = uuid.uuid4().hex[:12]
        self.cwd = cwd
        self.created_at = time.time()
        # Bumped on every _push() - a user message, a token, a tool call or
        # result. SessionManager.reap_idle() reads it to find a session
        # abandoned without DELETE (a closed tab, a killed browser) and close
        # it, which is what writes close()'s "session ended" audit record.
        self.last_activity_at = self.created_at
        # Caller identity that created this session (None = the owner). Set by the
        # /api/coder route so a scoped key can only see/steer the sessions IT made,
        # not the owner's full-capability sessions (session isolation).
        self.principal: Optional[str] = None
        # The sha256 of the keystore key that created this session, or None
        # (the owner key, open mode). The session ends when that key is revoked,
        # removed or expired (SessionManager watches it).
        self.key_hash: Optional[str] = None
        # auth.cuts_at_start of that key.
        self.key_cuts: Optional[int] = None
        self.restricted = restricted
        self.model = getattr(backend, "model_id", "")
        # Whether this session's model is a pin: always answered by it, or the
        # preferred model, which the server may replace when a request needs
        # something it lacks.
        self.model_pinned = bool(getattr(backend, "model_pinned", True))
        # A backend that reports why the server did not use a model that could
        # have answered has each report shown in this session's feed.
        if hasattr(backend, "on_routing_note"):
            backend.on_routing_note = (
                lambda text: self._push({"type": "info", "text": text}))
        self.auto_approve = auto_approve
        self.mode = mode
        self.dry_run = dry_run
        # Auto-approve file writes but still prompt before shell execution (the
        # CLI's --interactive-confirm). Only has an effect WITH auto_approve;
        # without it every destructive tool already prompts.
        self.interactive_confirm = interactive_confirm
        # Writes are captured as a unified diff and never reach disk. The CLI's
        # --patch-mode names an output FILE; the web form accumulates and then
        # downloads - see current_patch().
        self.patch_mode = patch_mode
        # Whether the caller ASKED for the OpenAI native tools protocol, and
        # whether the connected server can actually honour it. Two fields, so a
        # request that was dropped stays distinguishable from one applied.
        self.backend_info = dict(backend_info) if backend_info else None
        self.native_tools_requested = bool(getattr(backend, "native_tools", False))
        self.native_tools = (self.native_tools_requested
                             and bool(getattr(backend, "supports_native_tools", True)))
        # The last finished task's machine-readable result: the CLI's
        # --output-format json payload, kept so a client that is not holding the
        # SSE stream open can still read it (GET .../result). None until a task
        # has actually finished.
        self.last_result: Optional[dict] = None
        # True when the last checkpoint-save attempt raised; a later
        # successful save clears it. Never set for a restricted or
        # privacy-mode session, since those intentionally skip persistence.
        self.checkpoint_degraded = False
        # Events pushed while no events stream is open wait here for the next
        # stream (subscribe() hands them over).
        self.events = EventQueue()
        # One queue per open events stream (subscribe(), follow()).
        self._subscribers: list[EventQueue] = []
        self._events_lock = threading.Lock()
        # The number of the newest event, and the newest events as they were
        # pushed, for a stream that carries on after a number (follow()).
        self._number = 0
        self._recent: collections.deque[tuple[int, dict]] = collections.deque(maxlen=_QUEUE_MAX)
        # Bounded replay buffer so a reloaded page can rebuild the feed.
        self.history: list = []
        self._history_cut = False
        self._change_later: dict[str, list] = {}
        self.busy = False
        self.closed = False
        self._close_claim_lock = threading.Lock()
        self._close_claimed = False
        # Tools the user marked "always allow" on an approval card - those
        # skip the confirmation flow for the rest of this session.
        self.allowed_tools: set[str] = set()
        # Keyed by confirm id, not a single slot: a turn can dispatch 2+
        # non-destructive tool calls concurrently (agent/loop.py's
        # _execute_tools parallel batch), each needing its own confirmation in
        # flight. A single slot would let the second call's _confirm() clobber
        # the first's and orphan it until timeout.
        self._pending: dict[str, _PendingConfirm] = {}
        # Jobs of this session whose "keep it running?" card waits for an
        # answer, each with the time the hold ends (None: no end). While one
        # does, the idle reaper leaves the session open.
        self._job_cards: dict[str, Optional[float]] = {}
        self._job_cards_lock = threading.Lock()
        self.schedules = schedules
        if schedules is not None:
            from .schedules import when
            schedules.show = lambda job: self._push(
                {"type": "coder_schedule", "job_id": job.id, "name": job.name,
                 "when": when(job)})
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._task_files: dict = {}        # path -> writes before the task of the last run
        self._fix_open = False             # nothing happened since the last run ended
        self._fix_id: Optional[str] = None     # the offer to keep fixing, see _say_offer

        # The exit-code oracle for this GUI session: an explicit command, else
        # the project's detected check. A RESTRICTED session gets none: those
        # sessions have no process execution at all (SAFE_RESTRICTED_TOOLS), and
        # a verify command is process execution. The Agent enforces this too
        # (core.py).
        verify_cmd = None
        if not restricted:
            verify_cmd = verify or (
                self._detect_verify(cwd, language_context) if auto_verify else None)
        self.verify_cmd = verify_cmd
        self.verify_off = (not restricted and verify_cmd is None
                           and not verify and not auto_verify)
        self.verify_reason = (None if restricted or verify_cmd is not None
                              or self.verify_off
                              else self._no_check_reason(cwd, language_context))

        # Every tool that runs project code keeps its confirmation even under
        # auto_approve. A RESTRICTED session never has those tools, so the set
        # is left empty there.
        always_confirm: set = set()
        if interactive_confirm and not restricted:
            from localm.plugins.coder.agent.constants import EXECUTES_PROJECT_CODE
            always_confirm.add(EXECUTES_PROJECT_CODE)

        # Record WHERE this session ran, so the rail can offer it again later.
        # record_project refuses outright in privacy mode, and never raises.
        try:
            from localm.plugins.coder.projects import record_project
            record_project(cwd, mode)
        except Exception as _e:   # pragma: no cover - defensive, see above
            from localm.debuglog import logger
            logger.debug("coder projects: not recorded (%s)", _e)

        self.agent = Agent(
            backend,
            cwd=cwd,
            auto_approve=auto_approve,
            always_confirm=always_confirm,
            max_turns=max_turns,
            mode=parse_mode(mode),
            scope=scope,
            dry_run=dry_run,
            patch_mode=patch_mode,
            # Plan-mode tools ask on an approval card; ask_user is off.
            interactive_tools=True,
            schedules=schedules,
            disabled_tools=frozenset(disabled_tools or ()) | {"ask_user"},
            restricted=restricted,
            browser_enabled=browser_enabled,
            language_context=language_context,
            payer=payer,
            # None -> Agent reads .localcoder/system.md; a GUI-supplied string
            # (setup form) overrides it, mirroring the CLI --system flag.
            custom_instructions=custom_instructions,
            on_event=self._on_agent_event,
            # Passed ALWAYS, even under auto_approve. The agent only consults
            # it when its gate has already decided a call needs confirmation,
            # which under auto_approve happens for a tool named in
            # always_confirm (interactive_confirm puts the shell family there)
            # and for a LENIENT call recovered by the name-gated parser
            # fallback. Passing None for those would leave a web session with no
            # channel to ask on, and the agent would take its fail-closed branch
            # and refuse the call: a GUI session runs _loop(interactive=False),
            # so there is no terminal to fall back to.
            confirm_handler=self._confirm,
            server_side=True,
            verify_cmd=verify_cmd,
            verify_max_retries=verify_max_retries,
            **gen_kwargs,
        )
        self.agent.__dict__["page"] = self
        self.agent.turn_limit_asker = self._ask_turn_limit
        self.agent.turn_limit_reader = FOR_PAGE
        self.agent.checks_asker = self._ask_project_checks
        self.agent.links_asker = self._ask_links
        self.agent.on_model_followed = self._model_changed
        self.agent.verify_off = self.verify_off
        self.agent.typed_verify = None if restricted else verify
        self._say_project_notes()

    def _say_project_notes(self) -> None:
        """Say in the feed when the model is given the project notes."""
        if notes := self.agent.notes_news():
            code, name, text = notes
            self._push({"type": "info", "code": code, "file": name, "text": text})

    @staticmethod
    def _no_check_reason(cwd: Path, ctx=None):
        """Why the project's check cannot run (see verify.no_check_reason, with
        the session's language context *ctx*), or None. Best-effort like detection: a failure here is logged and leaves the
        session without a reason, never fails it."""
        try:
            from .verify import no_check_reason
            return no_check_reason(cwd, ctx)
        except Exception:                                      # noqa: BLE001
            import logging
            logging.getLogger(__name__).warning(
                "coder: could not work out why no check runs for %s", cwd,
                exc_info=True)
            return None

    @staticmethod
    def _detect_verify(cwd: Path, ctx=None):
        """The project's obvious check (with the session's language context
        *ctx*), or None. Best-effort: a detection
        failure means no oracle for this session, never a failed session, and is
        logged as a warning rather than swallowed."""
        try:
            from .verify import detect_verify_command
            return detect_verify_command(cwd, ctx)
        except Exception:                                      # noqa: BLE001
            import logging
            logging.getLogger(__name__).warning(
                "coder: could not detect a project check for %s; this session "
                "runs without exit-code verification", cwd, exc_info=True)
            return None

    # ------------------------------------------------------------------ #
    #  Event plumbing                                                     #
    # ------------------------------------------------------------------ #

    def _on_agent_event(self, event: dict) -> None:
        """Agent event hook: enrich write/edit/patch tool calls with a diff
        preview so the GUI can render them even under auto-approve. A call
        refused unread gets none."""
        if event.get("type") == "tool_call" and not event.get("refused") and \
                event.get("tool") in ("write_file", "edit_file", "patch_file"):
            from types import SimpleNamespace
            call = SimpleNamespace(name=event["tool"], args=event.get("args", {}))
            diff = self._diff_preview(call)
            if not diff and call.name == "patch_file":
                # The hunks as the model wrote them, headed with the file of the
                # call.
                hunks = str(call.args.get("diff") or "")
                path = call.args.get("path", "")
                diff = f"--- a/{path}\n+++ b/{path}\n" + hunks[max(hunks.find("@@"), 0):]
            if diff:
                event = {**event, "diff": diff}
        self._push(event)

    def _push(self, event: dict) -> None:
        """Number *event*, record it in the history and put it on every open
        stream's queue, or on ``events`` when no stream is open, dropping a
        queue's oldest event when it is full. The history holds text that
        streams in piece by piece in events of up to ``_JOINED_MAX`` characters.
        For a session without shell rights, the text of an ``info`` or ``error``
        event is what ``said_paths.told`` makes of it."""
        if (self.restricted and event.get("type") in ("info", "error")
                and isinstance(event.get("text"), str)):
            event = {**event, "text": told(event["text"], self.cwd)}
        self.last_activity_at = time.time()
        with self._events_lock:
            joined = _joined_text(self.history[-1], event) if self.history else None
            if joined is not None:
                self.history[-1] = joined
            else:
                self.history.append(event)
            if event.get("type") == "confirm_resolved":
                for change in self._change_later.pop(event["confirm_id"], ()):
                    self.history[:] = [change(e) if e.get("confirm_id") == event["confirm_id"]
                                       else e for e in self.history]
                    self._start_numbers_anew()
            if len(self.history) > _QUEUE_MAX:
                del self.history[: _QUEUE_MAX // 10]
                self._history_cut = True
            self._number += 1
            self._recent.append((self._number, event))
            for q in (list(self._subscribers) or [self.events]):
                try:
                    q.add(self._number, event)
                except RuntimeError:   # the stream's event loop is closed
                    self._subscribers.remove(q)

    def _start_numbers_anew(self) -> None:
        """No stream may carry on after a number given so far: it gets the whole
        history. For a history whose text was changed. Caller holds
        ``_events_lock``."""
        self._number += 1
        self._recent.clear()

    def kept_events(self) -> list[dict]:
        """What the page showed, as it is saved beside the conversation."""
        from .kept_page import kept
        with self._events_lock:
            events, cut = list(self.history), self._history_cut
        return kept(events, cut=cut)

    def rewrite_shown(self, change: Callable[[str], str]) -> None:
        """Apply *change* to every text of what the page showed so far. A question
        that waits keeps saying what will run; its text changes with its answer."""
        from .kept_page import joined, rewritten
        def changed(event: dict) -> dict:
            return {k: v if k in ("type", "tool", "call_id", "confirm_id", "outcome", "end", "role")
                    else rewritten(v, change) for k, v in event.items()}
        with self._events_lock:
            waiting = {e["confirm_id"] for e in self.history if e.get("type") == "confirm_request"}
            waiting -= {e["confirm_id"] for e in self.history if e.get("type") == "confirm_resolved"}
            for i, event in enumerate(events := joined(self.history)):
                if event.get("type") == "confirm_request" and event["confirm_id"] in waiting:
                    self._change_later.setdefault(event["confirm_id"], []).append(changed)
                else:
                    events[i] = changed(event)
            self.history[:] = events
            self._start_numbers_anew()

    def subscribe(self, replay: bool = False) -> tuple[list, EventQueue]:
        """A queue of its own for one events stream, which receives every event
        pushed after this call. Returns ``(snapshot, queue)``: with *replay* the
        snapshot is the history so far; without it, the events pushed while no
        stream was open. Each event reaches the stream once. A stream that
        subscribes after the session closed also gets a ``closed`` event. Pair
        with :meth:`unsubscribe`."""
        q = EventQueue()
        with self._events_lock:
            waiting = [event for _, event in self.events.drain()]
            snapshot = list(self.history) if replay else waiting
            self._join(q, snapshot)
        return snapshot, q

    def _join(self, q: EventQueue, sent: list[dict]) -> None:
        """Add *q* to the open streams. One that joins a closed session and does
        not find ``closed`` in *sent* gets it. Caller holds ``_events_lock``."""
        if self.closed and not any(e.get("type") == "closed" for e in sent):
            q.add(self._number, {"type": "closed"})
        self._subscribers.append(q)

    def follow(self, wake: Callable[[], object], *, replay: bool = False,
               after: Optional[int] = None) -> tuple[list[tuple[Optional[int], dict]], EventQueue]:
        """Like :meth:`subscribe`, with the number of each event, for one events
        stream. Returns ``(first, queue)``: what to send at once, and the queue
        of what comes later (read it with :meth:`take`); *wake* is called after
        every put.

        With *after*, ``first`` is every event numbered above it. When these are
        not all kept any more, or text shown before was changed since, it is a
        ``reset`` event and then the same as with *replay*: the history, whose
        events have no number (None), and ``replay_done`` with the number of the
        newest one. With neither, it is the events pushed while no stream was
        open."""
        q = EventQueue(wake)
        with self._events_lock:
            first: list[tuple[Optional[int], dict]] = [*self.events.drain()]
            if after is not None and (
                    after == self._number
                    or bool(self._recent) and self._recent[0][0] - 1 <= after < self._number):
                first = [(n, e) for n, e in self._recent if n > after]
            elif replay or after is not None:
                first = [] if after is None else [(None, {"type": "reset"})]
                first += [(None, e) for e in self.history]
                first.append((self._number, {"type": "replay_done", "asks_kept": self._kept_asks()}))
            self._join(q, [e for _, e in first])
        return first, q

    def take(self, q: EventQueue) -> tuple[list[tuple[int, dict]], bool]:
        """The events waiting on *q*, a queue of :meth:`follow`, with their
        numbers, and whether older ones were lost since the last call because
        the reader was too slow."""
        with self._events_lock:
            lost, q.lost = q.lost, False
            return q.drain(), lost

    def unsubscribe(self, q: EventQueue) -> None:
        """Stop putting events on *q*. Unknown queues are ignored."""
        with self._events_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _register_pending(self, pending: _PendingConfirm) -> None:
        """Put *pending* where answer_confirm and stop() find it."""
        with self._lock:
            self._pending[pending.id] = pending

    def _await_answer(self, pending: _PendingConfirm, *, own: bool) -> bool:
        """Block until *pending* is answered, the session is stopped or closed,
        or the configured coder_confirm_timeout (none by default) runs out.
        Returns False only when that timeout ran out; a stop or a close answers
        the card as rejected. A stop that came before the card was registered
        is seen through ``closed`` or through the asking agent's pending stop:
        the agent :func:`confirm.current_asker` names, else this session's own
        agent when *own* (it asked)."""
        from .confirm import current_asker
        asker = current_asker() or (self.agent if own else None)
        if self.closed or bool(getattr(asker, "stop_pending", False)):
            with self._lock:
                pending.stop()
        pending.answered.wait(timeout=_confirm_timeout())
        with self._lock:
            self._pending.pop(pending.id, None)
            return pending.answered.is_set()

    def _confirm(self, call, agent: Optional[str] = None) -> bool:
        """
        Block the agent thread until the browser approves or rejects this
        destructive tool call. Sends a confirm_request event with a diff
        preview for file-writing tools.

        *agent* names the sub-agent asking, or is None when this session's own
        agent is. It is the optional attribution keyword of the confirm-handler
        protocol (coder/confirm.py) and reaches the browser on the event.
        Concurrent sub-agents share this one channel, and a child's own
        tool_call events are NOT forwarded here (a session's agent does not
        share its children's events), so the card is the only place that
        attribution appears.
        """
        from .agent.constants import HOOK_RUN_TOOL
        from .agent.execution import current_call_id, note_unasked
        from .asks import Question, current_question
        from .display import exact_approval_required, names_off, search_question
        exact = exact_approval_required()
        question = search_question() if call.name == "web_search" else None
        # Tools granted "always allow" earlier in the session skip the flow,
        # except for a call that needs an approval of its own.
        if call.name in self.allowed_tools and not exact:
            note_unasked("session")
            command = call.args.get("command")
            # A sub-agent has no step on the page that could say it.
            if agent and isinstance(command, str):
                self._push({"type": "info", "code": "child_unasked", "name": agent, "command": command,
                            "text": f"sub-agent '{agent}': {command} ran without asking"})
            elif agent:
                args = {k: v for k, v in call.args.items() if k not in ("content", "old", "new", "diff")}
                if isinstance(args.get("edits"), list):
                    args["edits"] = [{"path": e.get("path")} for e in args["edits"] if isinstance(e, dict)]
                self._push({"type": "info", "code": "child_unasked_step", "name": agent, "tool": call.name,
                            "args": args, "text": f"sub-agent '{agent}': {call.name} ran without asking"})
            return True
        pending = _PendingConfirm(
            id=uuid.uuid4().hex[:8],
            tool=call.name,
            args=dict(call.args),
            diff=self._diff_preview(call),
            exact=exact,
            search_offer=question is not None,
        )
        names = names_off() if pending.diff else None
        asked = current_question() or Question()
        pending.boxed = asked.box is not None
        self._register_pending(pending)
        self._push({
            "type": "confirm_request",
            "confirm_id": pending.id,
            "tool": pending.tool,
            "args": pending.args,
            "diff": pending.diff,
            # The tools that this change takes off the project's always_confirm.
            "names_off": names.tools if names else None,
            # The step the question is about; None for a sub-agent's call and for
            # a project hook, which is asked about inside another call.
            "call_id": None if agent or call.name == HOOK_RUN_TOOL else current_call_id(),
            # Absent (None) for the session's own agent.
            "agent": agent,
            # True when the tool's ordinary "always allow" does not cover this call. Then
            # `box` says what "always" covers, None when the call is asked about each time.
            "exact": exact,
            **asked.event(),
            "search_offer": _search_offer() if question is not None else None,
        })
        answered = self._await_answer(pending, own=agent is None)
        # Always record the outcome in the event stream, so a reloaded page
        # does not replay the confirm_request with live approve/reject buttons
        # for a confirmation that was already answered, timed out, or was
        # force-rejected by stop().
        self._push({
            "type": "confirm_resolved",
            "confirm_id": pending.id,
            "tool": pending.tool,
            "approved": pending.approved if answered else False,
            "timed_out": not answered,
            "verdict": pending.verdict if answered else None,
        })
        if not answered:
            from .confirm import mark_unanswered
            mark_unanswered()
            return False
        if pending.feedback:
            self._push({"type": "user", "text": pending.feedback, "answer": True})
        if names is not None:
            names.said = True
        asked.always = pending.always and pending.approved
        if question is not None and pending.approved:
            question.choice = pending.search_choice
        if pending.verdict is not None:
            from .confirm import mark_plan_verdict
            mark_plan_verdict(pending.verdict, pending.feedback)
        return pending.approved

    def _ask_turn_limit(self, used: int, limit: int, default: int):
        """Ask the browser whether to give the task more turns at its turn
        limit (the asker protocol of turn_limit.py): sends a confirm_request
        for the ``turn_limit`` question and blocks the agent thread until it is
        answered. Returns the turns to add (0: no limit), ``turn_limit.STOP``
        when the user stopped the task (also by stopping or closing the session,
        also before the question was asked), or None when a configured
        coder_confirm_timeout ran out first."""
        from .turn_limit import STOP
        pending = _PendingConfirm(
            id=uuid.uuid4().hex[:8], tool="turn_limit",
            args={"turns": used, "max_turns": limit, "extend_by": default},
            diff=None)
        self._register_pending(pending)
        self._push({
            "type": "confirm_request",
            "confirm_id": pending.id,
            "tool": pending.tool,
            "args": pending.args,
            "diff": None,
            "agent": None,
            "exact": False,
            "exact_reason": None,
        })
        answered = self._await_answer(pending, own=True)
        approved = answered and pending.approved
        extend_by = (pending.extend_by if pending.extend_by is not None
                     else default) if approved else None
        self._push({
            "type": "confirm_resolved",
            "confirm_id": pending.id,
            "tool": pending.tool,
            "approved": approved,
            "timed_out": not answered,
            "verdict": None,
            "extend_by": extend_by,
        })
        if not answered:
            return None
        return extend_by if approved else STOP

    def _ask_project_checks(self, names: list[str]) -> Optional[tuple[bool, bool]]:
        """Ask the browser whether the project's own checks *names* may run (the
        asker protocol of project_checks.py), as _ask_to_allow does."""
        from .project_checks import Download
        downloads = [line for line in names if isinstance(line, Download)]
        return self._ask_to_allow("project_checks", {
            "checks": [name for name in names if name not in downloads],
            **({"downloads": [{"sdks": line.sdks, "own_sources": line.own_sources} for line in downloads]}
               if downloads else {})})

    def _ask_links(self, question) -> Optional[tuple[bool, bool]]:
        """Ask the browser whether files may be read from another computer
        (hook_trust.LinksQuestion), as _ask_to_allow does. Only the owner is asked: for
        a session of another key nothing is asked and None comes back."""
        if self.principal is not None:
            return None
        return self._ask_to_allow("project_links", question._asdict())

    def _ask_to_allow(self, tool: str, args: dict) -> Optional[tuple[bool, bool]]:
        """Put the yes or no question *tool* with *args* on a card, with a box that
        keeps the answer where the session may keep one. Returns ``(yes, keep)``, or
        None when the question ended without an answer: the task was stopped, the
        session closed, or a configured coder_confirm_timeout ran out."""
        pending = _PendingConfirm(
            id=uuid.uuid4().hex[:8], tool=tool,
            args={**args, "can_remember": self.principal is None}, diff=None)
        self._register_pending(pending)
        self._push({"type": "confirm_request", "confirm_id": pending.id, "tool": pending.tool,
                    "args": pending.args, "diff": None, "agent": None, "exact": True})
        self._await_answer(pending, own=True)
        self._push({"type": "confirm_resolved", "confirm_id": pending.id, "tool": pending.tool,
                    "approved": bool(pending.run_checks),
                    "timed_out": pending.run_checks is None, "verdict": None})
        if pending.run_checks is None:
            return None
        return pending.run_checks, pending.remember

    def _diff_preview(self, call) -> Optional[str]:
        """Unified diff of what a write/edit/patch call would change, in the
        folder of the agent that asks for it (a sub-agent may work in one of its
        own), or None: nothing would change, the patch does not apply, or the
        file's present text cannot or may not be read."""
        from .confirm import current_asker
        try:
            asker = current_asker() or self.agent
            cwd = Path(getattr(asker, "cwd", None) or self.cwd)
            restricted = bool(getattr(asker, "restricted", False))
            # edit_files spans several files, so it has no single old_content;
            # without a per-file diff the GUI approval card gets diff: null and
            # falls back to a raw JSON dump of the args.
            if call.name == "edit_files":
                return compute_multifile_diff(cwd, call.args.get("edits"))
            if call.name == "search_replace":
                return compute_search_replace_diff(
                    cwd, str(call.args.get("pattern", "")),
                    str(call.args.get("replacement", "")),
                    str(call.args.get("glob") or "**/*"),
                    restricted=restricted, allowed=asker._scope_filter())
            path_arg = call.args.get("path", "")
            if not path_arg or call.name not in ("write_file", "edit_file", "patch_file"):
                return None
            # A network or device path is never opened for a preview.
            if is_unc_or_device_path(str(path_arg)):
                return None
            # A restricted session is shown only what its read_file reads.
            if restricted and asker._unasked_read_target(str(path_arg)) is None:
                return None
            if getattr(asker, "patch_mode", False) is True:
                old_text, readable = asker._patch_overlay.read(path_arg), True
            else:
                old_text, readable = read_old_content_checked(cwd, path_arg)
            if not readable:
                return None
            return compute_tool_diff(call.name, call.args, old_text)
        except Exception:
            return None

    # ------------------------------------------------------------------ #
    #  Public API (called from web handlers)                              #
    # ------------------------------------------------------------------ #

    def send_message(self, text: str, _echo: bool = True, typed: Optional[Sequence[str]] = None) -> str:
        """
        Deliver a user message.

        Returns "started" when a new task begins, "queued" when the agent is
        mid-task (the message is injected at the next turn boundary as a
        steering note), or "closed" when the session is gone. *typed* are the texts
        the person typed of *text*, all of it when None.
        """
        with self._lock:
            if self.closed:
                return "closed"
            if self.busy:
                # Mid-task steering: hand the text to the running agent and
                # record it in the feed so every tab sees it was delivered.
                self.agent.queue_message(text, None if typed is None else "\n\n".join(typed))
                self._push({"type": "user", "text": text, "queued": True})
                return "queued"
            self.busy = True

        self._drop_offer()
        # In the event stream (and replay buffer) so reloaded pages see it too
        if _echo:
            self._push({"type": "user", "text": text})

        def _task():
            self._task_files = {f["path"]: f["writes"] for f in self.agent.changed_files()}
            return self.agent.run_task(text) if typed is None else self.agent.run_task(text, typed=typed)
        self._start(_task)
        return "started"

    def keep_fixing(self, offer: str) -> bool:
        """Go on with the task of the last run until its tests pass, or run the tests its
        request left out (:meth:`_offers`). *offer* is the id of
        the newest ``keep_fixing`` event; it starts one run. False, and nothing starts,
        when it is not open any more."""
        with self._lock:
            kind = self._offers()
            if self.closed or self.busy or not offer or offer != self._fix_id or not kind:
                return False
            self.busy, self._fix_id = True, None
        self._fix_open = False
        self._push({"type": "keep_fixing", "id": None, "started": True, "tests": kind != "fix", "all": kind == "all"})
        self._start({"tests": self.agent.run_tests_now, "all": self.agent.run_all_tests_now}.get(kind, self.agent.keep_fixing))
        return True

    def _offers(self) -> str:
        """What the end of the last run can be gone on with: "fix" its failing tests, run the
        "tests" its request left out, "all" tests after those of the changed files, or "" for nothing."""
        return ("fix" if self.agent.may_keep_fixing() else "tests" if self.agent.may_run_tests()
                else "all" if self.agent.may_run_all_tests() else "")

    def _drop_offer(self) -> None:
        """Take back the offer to keep fixing the tests of the last run."""
        self._fix_open = False
        self.say_offer()

    def say_offer(self) -> None:
        """Tell every page whether the newest end can be gone on with: an event
        ``keep_fixing`` with the id ``keep_fixing()`` takes, or None once it is gone."""
        with self._lock:
            kind = self._offers() if self._fix_open and not self.busy and not self.closed else ""
            if bool(kind) == bool(self._fix_id):
                return
            self._fix_id = uuid.uuid4().hex if kind else None
            self._push({"type": "keep_fixing", "id": self._fix_id, "tests": kind in ("tests", "all"), "all": kind == "all"})

    def _start(self, work) -> None:
        """Run *work*, which returns the agent's answer, on a thread of its own. The caller
        holds ``busy``."""
        def _run():
            # This run's OWN result dict, captured at the point it is built so
            # persist_checkpoint() below always annotates it specifically -
            # never whatever self.last_result happens to hold when that call
            # returns, which a second task started after busy clears could
            # already have replaced with its own.
            own_result: Optional[dict] = None
            try:
                final = work()
                payload = {
                    "type": "final",
                    "text": final,
                    "ok": self.agent.last_run_ok,
                    "end": end_of(self.agent),
                    "tests": self.agent._run_end.tests() if self.agent._run_end else {},
                    # "passed"/"failed"/"inconclusive"/null. Separate from
                    # "ok": a check that could not run is neither.
                    "verify_state": self.agent.last_verify_state,
                    "turns": self.agent.turns,
                    "total_tokens": self.agent.total_tokens,
                    # The files this task wrote, not every file of the session.
                    "changed_files": [f["path"] for f in drop_created_and_deleted(self.agent.changed_files())
                                      if f["writes"] != self._task_files.get(f["path"])],
                    "untested": self.agent.untested_files(),
                }
                # Latch the same numbers for GET .../result BEFORE pushing, so
                # a client woken by the event cannot race ahead of the record it
                # is about to ask for. `response` mirrors the CLI's
                # --output-format json key name; `text` is what the SSE
                # consumers read.
                self.last_result = {k: v for k, v in payload.items()
                                    if k != "type"}
                self.last_result["response"] = final
                own_result = self.last_result
                self._push(payload)
            except Exception as e:
                self._push({"type": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                with self._lock:
                    self.busy, self._fix_open = False, True
                # Save the conversation so it can be resumed later. A run that
                # ended normally was already kept as the finished checkpoint by
                # the agent; this re-saves the current state after every task
                # (a run that raised stays interrupted). No-op in privacy mode.
                self.persist_checkpoint(own_result)
                # A message queued in the task's final moments would otherwise
                # sit until the user sends again - run it as a follow-up task.
                leftover = self.agent._drain_queued()
                if leftover and not self.closed:
                    self._push({"type": "info",
                                "text": "running queued message(s) as a follow-up"})
                    self._send_left(leftover)
                self.say_offer()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def _send_left(self, leftover: list[tuple[str, str]]) -> None:
        """Send what was queued and not delivered as one message."""
        self.send_message("\n\n".join(text for text, _ in leftover), _echo=False,
                          typed=[typed for _, typed in leftover])

    def _free(self) -> None:
        """Give back ``busy`` after work that was no task, and run what was sent
        meanwhile."""
        with self._lock:
            self.busy = False
        leftover = self.agent._drain_queued()
        if leftover and not self.closed:
            self._push({"type": "info",
                        "text": "running queued message(s) as a follow-up"})
            self._send_left(leftover)
        self.say_offer()

    def run_estimate(self, task: str) -> dict:
        """One planning turn on this session, claimed like an ordinary task.

        Estimating is a second TRIGGER for the shared backend alongside
        ``send_message``. Two concurrent turns on one backend interleave on its
        per-call state, ``last_usage`` in particular, which this function reads
        AFTER its own call returns. ``busy`` is therefore taken under the same
        lock ``send_message`` uses, making the two mutually exclusive, and a
        caller that loses the race is told by a raise, never silently queued.

        The drain in the ``finally`` is the other half: while an estimate holds
        ``busy``, ``send_message`` queues rather than starts, and the only other
        code that re-runs a queued message is the task thread's own finally. No
        checkpoint is persisted: an estimate changes no conversation.
        """
        from .estimate import estimate_task
        with self._lock:
            if self.closed:
                raise SessionUnavailable("closed")
            if self.busy:
                raise SessionUnavailable("busy")
            self.busy = True
        try:
            result = estimate_task(self.agent, task)
        finally:
            self._free()
        self.push_estimate(task, result)
        return result

    def push_estimate(self, task: str, result: dict) -> None:
        """Put an estimate into the session feed (and the replay buffer).

        A dedicated event type rather than an ``info`` line, so a consumer can
        render multi-paragraph prose and can tell a plan that was never executed
        apart from a turn that was. It carries the task it answered, which the
        composer no longer shows by the time it is replayed."""
        self._push({
            "type": "estimate",
            "task": task,
            "text": result.get("estimate") or "",
            "prompt_tokens": result.get("prompt_tokens"),
            "total_tokens": result.get("total_tokens"),
        })

    @_holds_busy(None)
    def undo(self) -> Optional[str]:
        """Revert the last undoable file operation. None when nothing to undo."""
        undone = self.agent.undo()
        if undone is not None:
            self._drop_offer()
        return undone

    @_holds_busy(False)
    def compact(self) -> bool:
        """Summarise old conversation history. False when nothing to compact
        or the agent is mid-task."""
        return self.agent.compact()

    # ------------------------------------------------------------------ #
    #  Mid-session settings (the REPL's /approve, /scope, /verify, /cd)    #
    # ------------------------------------------------------------------ #

    def set_auto_approve(self, value: bool) -> None:
        """Grant or REVOKE auto-approve on a live session (the REPL's /approve).

        NOT busy-guarded, unlike set_model(): revoking mid-run is the
        safety-relevant half of this control. The writes are plain attribute
        assignments, read at the next tool dispatch, so there is nothing to
        tear.

        THE CONFIRM HANDLER IS THE LOAD-BEARING HALF, NOT THE FLAG. A GUI
        session runs _loop(interactive=False), so when a destructive tool needs
        confirmation and confirm_handler is None the agent takes its fail-closed
        branch and DENIES the call outright, leaving a session that can only
        refuse. This installs the handler if it is missing.

        __init__ installs it for every session it builds, so this covers a
        CoderSession whose agent was built or swapped some other way.
        """
        self.auto_approve = bool(value)
        self.agent.auto_approve = bool(value)
        if self.agent.confirm_handler is None:
            self.agent.confirm_handler = self._confirm

    def set_scope(self, scope: Optional[str]) -> Optional[str]:
        """Set or clear the file-tool glob confinement (the REPL's /scope).

        Not busy-guarded, as with set_auto_approve: TIGHTENING a scope mid-run
        is a safety action. The scope never enters the system prompt
        (build_system_prompt takes no scope argument), so there is no prompt to
        rebuild and no window in which the model believes one boundary while the
        dispatcher enforces another.

        Newly setting a scope re-emits the "a scope does not confine the shell
        tools" notice, the same one a scope passed at session start emits.
        """
        scope = (scope or "").strip() or None
        had = self.agent.scope
        self.agent.scope = scope
        if scope and scope != had:
            try:
                self.agent._notify_scope_does_not_confine_shell()
            except Exception:                                      # noqa: BLE001
                # Best-effort: the enforcement change has already been applied
                # above, and losing the notice must not lose the scope.
                pass
        return scope

    @in_payers_environment
    def set_verify(self, command: Optional[str], *, detect: bool = False):
        """Set, re-detect, or turn off the exit-code oracle (the REPL's /verify).

        Returns the new command (a shell string or an argv list), or None for
        off. Raises SessionUnavailable for a RESTRICTED session: those have no
        process execution at all (SAFE_RESTRICTED_TOOLS), and a verify command
        IS process execution. __init__ refuses it at creation too.
        """
        if self.restricted:
            raise SessionUnavailable(
                "A restricted session runs no commands, so it has no "
                "verification check to set.")
        typed = None
        if detect:
            new = self._detect_verify(self.cwd, getattr(self.agent, "language_context", None))
        elif command is None:
            new = None
        elif self.verify_cmd is not None and command.strip() == _verify_text(self.verify_cmd):
            new, typed = self.verify_cmd, self.agent.typed_verify
        else:
            new = typed = command.strip() or None
        self.agent.verify_cmd, self.agent.typed_verify = new, typed
        self.verify_cmd = new
        self.verify_off = new is None and not detect
        self.agent.verify_off = self.verify_off
        self.verify_reason = (self._no_check_reason(self.cwd,
                                                    getattr(self.agent, "language_context", None))
                              if new is None and detect else None)
        return new

    @in_payers_environment
    @_holds_busy(False)
    def set_cwd(self, cwd: Path) -> bool:
        """Move a live session to another project directory (the REPL's /cd).

        False when the agent is mid-task. Busy-guarded where the settings above
        are not: this rebuilds the project map AND the system prompt, which
        would change the prompt out from under a request already in flight.

        The CALLER owns the UNC/device refusal and must run this off the event
        loop, since it scans the project tree.
        """
        cwd = project_path(cwd)
        self.agent.set_cwd(cwd)
        self.cwd = cwd
        self._drop_offer()
        self._say_project_notes()
        self._say_kept_asks()
        self.follow_verify()
        return True

    def which_tests(self) -> dict:
        """The choices of the tests that run for this project: for each of ``which_tests.CHOICES`` the *own* one, None without
        one, and that of the *settings*."""
        from . import which_tests as w
        return {when: {"own": w.own(self.cwd, when), "settings": w.setting(when)} for when in w.CHOICES}

    def follow_verify(self) -> None:
        """Take up the check command the agent has now, or why there is none."""
        self.verify_cmd = self.agent.verify_cmd
        self.verify_reason = (
            None if self.restricted or self.verify_off or self.verify_cmd is not None
            else self._no_check_reason(self.cwd, self.agent.language_context))

    def ask_checks_again(self) -> None:
        """Forget the answer about this project's checks (the REPL's /verify ask).
        Raises SessionUnavailable, saying why, when the answer stays."""
        if self.restricted or self.principal is not None:
            raise SessionUnavailable("Only the owner's own sessions can be asked again.")
        from .project_checks import AGAIN, ask_again
        line = ask_again(self.agent)
        if line != AGAIN:
            raise SessionUnavailable(line.replace(" (/approve)", ""))

    # ------------------------------------------------------------------ #
    #  Project memory (the REPL's /memory, /remember, /forget)             #
    # ------------------------------------------------------------------ #

    def memory(self) -> dict:
        """The project-memory file as this session sees it.

        TWO texts, which legitimately differ: ``text`` is what is on disk,
        ``injected`` is what the model actually reads (capped at the injection
        budget, with a visible notice appended when the file was cut).
        ``warning`` carries the user-facing form of that cap plus the
        unreadable-file case, so a memory that could not be read never looks
        like a memory that is simply empty.
        """
        from localm.plugins.coder.memory import find_memory_file, memory_warning, shown_text
        p = find_memory_file(self.cwd)
        hidden = self.agent._data_hidden()
        kept = hidden is not None and p is not None and hidden(p)
        if kept:
            p = None
        text = ""
        unreadable = False
        if p is not None:
            try:
                text = shown_text(p)
            except OSError:
                unreadable = True
        return {
            "path": str(p) if p is not None else None,
            "exists": p is not None,
            "unreadable": unreadable,
            "text": text,
            "injected": self.agent._memory,
            "warning": None if kept else memory_warning(self.cwd) or None,
        }

    def remember(self, text: str) -> dict:
        """Append a bullet AND refresh the system prompt (agent.remember does
        both).

        This goes through the agent rather than writing the file directly
        because a plain file edit never calls reload_memory, so it would not
        reach the running session until the next one.

        The returned memory dict carries ``added``: False when the note was
        already there and nothing changed.
        """
        before = self.memory().get("text")
        self.agent.remember(text)
        out = self.memory()
        out["added"] = out.get("text") != before
        return out

    def forget(self, pattern: str) -> dict:
        """Drop matching bullets and refresh the prompt.

        ``removed`` and ``had_file`` are reported separately from the resulting
        memory so "there is no memory file" and "no entry matched" stay
        distinguishable.
        """
        p, n = self.agent.forget(pattern)
        return {"removed": n, "had_file": p is not None, **self.memory()}

    # ------------------------------------------------------------------ #
    #  Background work started by THIS session (the REPL's /bg)            #
    # ------------------------------------------------------------------ #

    def background(self) -> dict:
        """This session's background jobs, plus what has aged out of the table.

        Filtered by this session's own job-owner id, never the whole registry:
        get_registry() is PROCESS-WIDE, and job labels are full command lines,
        so an unfiltered list would hand a scoped key the owner's commands. The
        CLI passes no owner and lists everything, which for a one-session
        process is the same answer.

        ``dropped`` is reported rather than omitted, so an evicted sub-agent
        completion is not a silent truncation.
        """
        from localm.plugins.coder.background import get_registry
        registry = get_registry()
        owner = getattr(self.agent, "job_owner", None)
        return {
            "jobs": registry.list_status(owner=owner),
            "dropped": registry.dropped_for(owner),
        }

    def set_model(self, model: str, pinned: Optional[bool] = None) -> bool:
        """Repoint this session's backend at a different model, in place:
        conversation history, tools and agent state are untouched, and no new
        Agent or backend is built. The backend otherwise keeps sending the
        model name it was created with on every request (HTTPBackend._body()),
        so a model switch elsewhere in the app never reaches a running session.

        False when the agent is mid-task (the same busy guard undo()/compact()
        use, so a turn cannot be answered by a model that changed under it).
        Raises ModelSwitchUnsupported, with the session unchanged, when the
        backend has no set_model to repoint. Only HTTPBackend has one.

        *pinned*, when given, makes *model* this session's pin (True) or its
        preferred model (False); see ``model_pinned``."""
        with self._lock:
            if self.busy:
                return False
        self.agent.set_model(model)
        if pinned is not None and hasattr(self.agent.backend, "model_pinned"):
            self.agent.backend.model_pinned = bool(pinned)
            self.model_pinned = bool(pinned)
        self._model_changed(model)
        return True

    def _model_changed(self, model: str) -> None:
        """Keep info() and the open pages with the model the agent now uses."""
        if self.backend_info and isinstance(self.backend_info, dict):
            self.backend_info["model"] = model
        self.model = model
        self._push({"type": "info", "code": "model_changed", "model": model,
                    "text": f"Model switched to {model}"})

    def _next_model(self) -> str:
        source = getattr(self.agent.backend, "model_source", None)
        name = source() if callable(source) else None
        return name if isinstance(name, str) and name else self.model

    def follow_model_rename(self, old_name: str, new_name: str) -> None:
        """Keep using the same model after it was renamed: the next request names
        it *new_name*. Nothing else about the session changes. No effect when this
        session's model is not *old_name*."""
        if self.model != old_name:
            return
        backend = self.agent.backend
        set_model = getattr(backend, "set_model", None)
        if set_model is not None:
            set_model(new_name)
        elif hasattr(backend, "_model_id"):
            backend._model_id = new_name
        self.agent._model_name = new_name
        if isinstance(self.backend_info, dict):
            self.backend_info["model"] = new_name
        self.model = new_name

    def audit_log_path(self) -> Optional[Path]:
        """Path of the JSONL audit log (log/full modes), or None in privacy mode."""
        return getattr(self.agent._audit, "path", None)

    def changed_files(self) -> list:
        """Files the agent has changed this session (safe to call mid-task)."""
        return self.agent.changed_files()

    def session_diff(self, path: Optional[str] = None) -> str:
        """Cumulative diff of the session's changes (all files or one)."""
        return self.agent.session_diff(path)

    def persist_checkpoint(self, result: Optional[dict] = None) -> None:
        """Save the conversation so it can be resumed later.

        No-ops for a restricted session, a privacy-mode session, and an empty
        conversation - none of those is a failure, so none of them touches
        ``self.checkpoint_degraded`` or pushes an event. The privacy-mode
        check is repeated here rather than left to ``agent.save_checkpoint()``
        alone, so this method's own failure branch is never reached for a
        save this session never attempts.

        Otherwise calls ``agent.save_checkpoint()`` and treats both a raised
        exception and a returned ``False`` (the write itself failed) as
        failure: either one sets ``self.checkpoint_degraded`` and pushes a
        visible "info" event naming it. A successful save clears the flag.
        This method itself never raises.

        *result* is the caller's OWN task-result dict - never re-read from
        ``self.last_result`` here, because a second task can replace that
        attribute with ITS OWN dict before this call returns, which would
        attach one task's checkpoint status to a different task's result.
        When given, its "checkpoint_degraded" key is updated to match, so
        GET .../result reflects the same status as :meth:`info`.

        Safe to call after every task and on close.
        """
        # Restricted (scoped-key) sessions are ephemeral and cannot be resumed
        # (resume is owner-only), and they all share the forced project-root
        # cwd, so persisting them would clobber the OWNER's checkpoint for that
        # root.
        if self.restricted:
            return
        if self.agent.mode == SessionMode.PRIVACY:
            return
        if not self.agent._messages:
            return
        detail = None
        try:
            ok = self.agent.save_checkpoint()
        except Exception as exc:
            ok = False
            detail = str(exc)
        if not ok:
            self.agent._audit.notice(
                "checkpoint_persist_failed", detail or "write failed; see the debug log")
            self._push({"type": "info",
                        "text": "Task completed, but the resume checkpoint "
                                "could not be saved."})
        self.checkpoint_degraded = not ok
        if result is not None:
            result["checkpoint_degraded"] = self.checkpoint_degraded

    @property
    def checkpoint_id(self) -> str:
        """Which saved conversation this session reads and writes.

        The same id a /api/coder/dormant row carries, so the two can be
        compared directly. Minted when the Agent is constructed and replaced by
        a successful resume, so it always names the conversation currently
        loaded, never the one this session started life with.
        """
        return self.agent._checkpoint_id

    def resume_from_checkpoint(self, checkpoint_id: Optional[str] = None) -> bool:
        """Load a saved conversation back into the agent and show it in the feed:
        what the page showed of it (``kept_page``), or for one saved without that a
        summary built by :func:`recap_rows`. The model gets the FULL restored
        history. True when something was restored.

        *checkpoint_id* is None, the default, to restore this cwd's MOST RECENT
        conversation. Pass an id from ``list_checkpoints()`` to continue one
        PARTICULAR past session.

        An id that no longer resolves returns False rather than falling back to
        the newest conversation."""
        try:
            data = self.agent.resume_session(checkpoint_id)
        except Exception:
            data = None
        if not data:
            return False
        finished = checkpoint_state(data) == STATE_FINISHED
        when = format_saved_time(data.get("interrupted_at"))
        kind = "finished" if finished else "interrupted"
        which = (f"your last {kind} session here" if checkpoint_id is None
                 else f"the {kind} session “{data.get('title') or 'a past session'}”")
        tail = ("Your next message continues this conversation." if finished
                else "Continue where you left off.")
        self._push({"type": "info",
                    "text": f"Resumed {which} (saved {when}, "
                            f"{count_turns(data.get('turns', 0))}). {tail}"})
        # Live-attribute access, not a top-level import, so a patched
        # agent.TOOL_REGISTRY is honoured, matching every read site inside the
        # agent package. Imported locally because sessions.py reaches into the
        # agent package lazily, at the point of use.
        import localm.plugins.coder.agent as _agent
        tool_names = set(_agent.TOOL_REGISTRY) - self.agent.hidden_tools
        from .kept_page import played
        shown = played(data.get("page"))
        if not shown:
            shown = [{"type": "history", **row, "kept": True}
                     for row in recap_rows(self.agent._messages, tool_names,
                                           self.agent._call_schemas())]
            shown.append({"type": "earlier", "kept": True})
        for event in [*shown, {"type": "kept_end"}]:
            self._push(event)
        return True

    def info(self) -> dict:
        """Summary dict for the session list endpoint.

        "model" is the name this session's NEXT request uses: the model the
        server has in use for a session that follows it (``model_source``), else
        whatever set_model() last set, or the creation-time model when it was
        never called."""
        from .hook_trust import TrustStoreUnreadable
        from .project_checks import answer as checks_answer, verify_declined
        try:
            checks_said = checks_answer(self.agent)
        except TrustStoreUnreadable:
            checks_said = None
        return {
            "id": self.id,
            # Which SAVED conversation is loaded here; "id" above names this
            # live session. Matches a /api/coder/dormant row id.
            "checkpoint_id": self.checkpoint_id,
            # True when the last save of that checkpoint failed; a later
            # successful save clears it back to false. Always false for a
            # restricted or privacy-mode session, which never attempt one.
            "checkpoint_degraded": self.checkpoint_degraded,
            "cwd": str(self.cwd),
            "model": self._next_model(),
            # True: every request is answered by "model". False: "model" is
            # preferred, and a request it cannot serve (structured tool calls,
            # a longer conversation) is answered by an installed model that
            # can; "answered_by" names the model that answered last.
            "model_pinned": self.model_pinned,
            "answered_by": getattr(self.agent.backend, "answered_model", None),
            # Why the last request was not answered by a model that could have
            # answered it (skipped, or failed to load); None otherwise.
            "routing_note": getattr(self.agent.backend, "routing_note", None),
            "mode": self.mode,
            "auto_approve": self.auto_approve,
            "plan_mode": bool(getattr(self.agent, "plan_mode", False)),
            "run_nothing": bool(getattr(self.agent, "run_nothing", False)),
            # The LIVE glob, not the one passed at creation: it is settable
            # mid-session, so a creation-time snapshot would not be what is
            # actually in force.
            "scope": self.agent.scope,
            # Whether this is a shared-key session, so a client can say that
            # changing directory and setting a verification command are
            # unavailable instead of offering both and collecting a 403 and a
            # 409.
            "restricted": self.restricted,
            "dry_run": self.dry_run,
            "interactive_confirm": self.interactive_confirm,
            "patch_mode": self.patch_mode,
            # EFFECTIVE, not requested. `native_tools_requested` sits alongside
            # it so a UI can say "you asked and did not get it" rather than
            # showing the box unticked with no explanation.
            "native_tools": self.native_tools,
            "native_tools_requested": self.native_tools_requested,
            # Which model server this session talks to, and whether that is off
            # this machine. Reported for the LIFE of the session, not only at
            # the moment it was chosen. Carries no credential.
            "backend_info": self.backend_info,
            "busy": self.busy,
            "turns": self.agent.turns,
            "total_tokens": self.agent.total_tokens,
            "created_at": self.created_at,
            "pending_confirm": bool(self._pending),
            "allowed_tools": sorted(self.allowed_tools),
            # The tools that went missing from the project's always_confirm and still ask.
            "asks_kept": self._kept_asks(),
            "changed_files": len(self.agent.changed_files()),
            # What this session verifies with, so the GUI can show the real gate
            # instead of leaving the user to guess whether one is running.
            "verify": (_verify_text(self.agent.verify_cmd)
                       if self.agent.verify_cmd is not None else None),
            # Why no check runs when the project has a test setup but none can
            # (null when a check runs, verification was turned off, or the
            # project simply has none), and whether it was turned off.
            "verify_reason": self.verify_reason,
            # Whether LocaLM found the command itself, so that "which_tests" says when it runs.
            "verify_found": self.agent.verify_cmd is not None and self.agent.check_was_found(),
            "which_tests": None if self.restricted or self.principal is not None else self.which_tests(),
            "verify_off": self.verify_off,
            # Whether the person said no to the project's checks, whether that covers
            # "verify" (not one they typed), and whether checks_ask_again works here.
            "checks_declined": checks_said is False,
            "verify_declined": checks_said is False and verify_declined(self.agent),
            "checks_ask_again": (checks_said is not None and not self.restricted
                                 and self.principal is None),
            # How many fix attempts the exit-code oracle gets before it reports
            # failure - the web equivalent of the CLI's --goal-max-iters.
            "verify_max_retries": self.agent.verify_max_retries,
            # Whether there is anything to download from GET .../patch: a plain
            # has-it-or-not, never a file count.
            "has_patch": self.patch_mode and self.agent.has_patch(),
        }

    def settle_kept_asks(self, put_back: bool, names: list[str]) -> list[str]:
        """Agent.settle_kept_asks, and which tools are still kept."""
        self.agent.settle_kept_asks(put_back, names)
        return self._say_kept_asks()

    def _say_kept_asks(self) -> list[str]:
        """Tell the page which tools are kept now."""
        names = self._kept_asks()
        self._push({"type": "asks_settled", "names": names})
        return names

    def _kept_asks(self) -> list[str]:
        return [] if self.restricted else sorted(getattr(self.agent, "kept_asks", ()))

    def current_patch(self) -> str:
        """The accumulated patch-mode diff, WITHOUT consuming it.

        Never ``agent.flush_patch()``: that clears the buffer, so a second
        reader (a reloaded tab, a retry, a status poll) would get an empty patch
        and no error."""
        return self.agent.current_patch()

    def answer_confirm(self, confirm_id: str, approved: bool,
                       always_allow: bool = False,
                       verdict: Optional[str] = None,
                       feedback: str = "",
                       extend_by: Optional[int] = None,
                       search_choice: Optional[str] = None,
                       remember: bool = False) -> bool:
        """Resolve a pending confirmation. False if id doesn't match or it has
        an answer already: the first one stays.

        ``always_allow`` (only honoured on approval) whitelists the tool for
        the rest of the session - later calls skip the confirmation flow. For a
        question with a ``box`` it covers what that box says, and it is ignored
        for one that has neither.

        ``verdict`` ("approve", "autorun" or "revise") and ``feedback`` apply
        to a plan approval (``exit_plan_mode``) only: "autorun" approves it and
        switches on auto-run for the task, "revise" rejects it with the user's
        note. A verdict that contradicts ``approved`` is ignored.

        ``extend_by`` applies to a turn-limit question (``turn_limit``) only:
        the turns an approval gives the task, 0 for no limit; None gives the
        number the question offered. A rejection stops the task.

        ``search_choice`` ("all" or "wikipedia") applies to the first-time web
        search question only: what an approval switches on. An approval without
        it keeps no choice, and that search asks Wikipedia only.

        ``remember`` applies to the project-checks and project-links questions only:
        the answer, yes or no, is kept for the folder. Ignored in a session the owner did not
        start."""
        with self._lock:
            pending = self._pending.get(confirm_id)
            if pending is None or pending.answered.is_set():
                return False
            # A plan approval and a turn-limit question are never made automatic.
            pending.always = bool(approved and always_allow and pending.boxed)
            if (approved and always_allow and not pending.exact
                    and pending.tool not in ("exit_plan_mode", "turn_limit", "project_checks",
                                             "project_links")):
                self.allowed_tools.add(pending.tool)
            pending.approved = approved
            pending.search_choice = (search_choice or "") if (
                pending.search_offer and approved) else ""
            if pending.tool in ("project_checks", "project_links"):
                pending.run_checks = bool(approved)
                pending.remember = bool(remember) and self.principal is None
            if pending.tool == "turn_limit" and approved and extend_by is not None:
                pending.extend_by = int(extend_by)
            if pending.tool == "exit_plan_mode":
                if approved and verdict == "autorun":
                    pending.verdict = "autorun"
                elif not approved:
                    pending.verdict = "revise"
                    pending.feedback = (feedback or "").strip()
            pending.answered.set()
            return True

    def stop(self) -> None:
        """Request the agent to stop at the next safe point; unblock confirms."""
        self.agent.request_stop()
        with self._lock:
            for pending in self._pending.values():
                pending.stop()

    def hold_for_job_card(self, job_id: str) -> None:
        """Keep this session open for the card that asks what to do with the
        running job *job_id*, until it is answered (:meth:`job_card_answered`),
        the job ends or is kept, the hold runs out, or the session is closed."""
        hold = job_card_hold_s()
        with self._job_cards_lock:
            self._job_cards.setdefault(
                job_id, None if hold is None else time.monotonic() + hold)

    def job_card_answered(self, job_id: str) -> None:
        with self._job_cards_lock:
            self._job_cards.pop(job_id, None)

    def holds_job_card(self) -> bool:
        """Whether a card of this session still waits for an answer: one of a
        background job, or one of a scheduled job that is only in memory. A card
        whose job ended, was kept (here or from the CLI) or is no longer known,
        or whose hold ran out, no longer counts."""
        if self.schedules is not None and self.schedules.unsaved():
            return True
        from .jobctl import get as _get_job
        now = time.monotonic()
        with self._job_cards_lock:
            ids = list(self._job_cards.items())
        live = False
        for job_id, deadline in ids:
            gone = deadline is not None and now >= deadline
            if not gone:
                try:
                    job = _get_job(job_id)
                    gone = (job is None or not job.active
                            or getattr(job, "disposition", "") == "keep")
                except Exception:               # noqa: BLE001
                    from localm.debuglog import logger
                    logger.warning("coder: the job behind card %s could not be "
                                   "read; its session stays open", job_id, exc_info=True)
                    gone = False
            if gone:
                self.job_card_answered(job_id)
            else:
                live = True
        return live

    def _release_jobs(self) -> None:
        """Stop this session's background jobs that the user did not keep
        (``jobctl.release``). Never raises; each job stopped is logged at INFO,
        a job that could not be stopped or a release that failed at WARNING."""
        try:
            from .jobctl import log_stopped, release
            owner = getattr(self.agent, "job_owner", None)
            if owner:
                log_stopped(release(owner), f"closed session {self.id}")
        except Exception:
            from localm.debuglog import logger
            logger.warning("coder: stopping the jobs of closed session %s failed",
                           self.id, exc_info=True)

    def _wait_for_run_end(self) -> None:
        """Wait up to ``_RUN_END_WAIT_S`` for this session's task thread to
        end after ``stop()``, so every audit record the run still writes lands
        before the audit file closes. A run still going after that is logged at
        WARNING: its later records are lost. Never waits on the calling
        thread itself."""
        deadline = time.monotonic() + _RUN_END_WAIT_S
        seen: Optional[threading.Thread] = None
        # A run that ends can have started a follow-up run (its queued
        # message) just before ``closed`` was set; that one is waited on too.
        while True:
            thread = self._thread
            if thread is None or thread is threading.current_thread() or thread is seen:
                return
            thread.join(max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                from localm.debuglog import logger
                logger.warning("coder: the run of session %s was still going %.1fs "
                               "after its stop; the audit records it writes from "
                               "now on are lost", self.id, _RUN_END_WAIT_S)
                return
            seen = thread

    def close(self) -> None:
        """Terminate the session: stop the agent and poison the event queue,
        and stop its background jobs that the user did not keep. Runs once: a
        session closed directly and swept again by a stop is not closed twice."""
        with self._close_claim_lock:
            if self._close_claimed:
                return
            self._close_claimed = True
        # Save the conversation first so "Continue last session" works after a
        # graceful close or a server shutdown. Best-effort.
        try:
            self.persist_checkpoint()
            self.closed = True
            with self._job_cards_lock:
                self._job_cards.clear()
            self.stop()
            self._push({"type": "closed"})
            # The task thread writes audit records until it sees the stop;
            # the agent's audit file closes only after it has ended.
            self._wait_for_run_end()
            try:
                self.agent.close()
            except Exception:
                from localm.debuglog import logger
                logger.warning("coder: the session did not close cleanly", exc_info=True)
        except BaseException:
            # A step before the agent's close raised: the audit file is still
            # open, so a later close (the stop's sweep) must still run.
            with self._close_claim_lock:
                self._close_claimed = False
            raise
        finally:
            # The session's run ends here, also when a step above raised: its
            # background jobs that the user did not keep stop now; kept ones
            # run until the server stops.
            self._release_jobs()
            if self.schedules is not None:
                self.schedules.forget()
            drop_answers(self.id)
        # A browser this session opened outlives it otherwise: it is a real
        # Chromium plus its driver, holding the session's cookies and storage,
        # and nothing else ever closes it.
        try:
            from .tools.browser import close_for_owner
            close_for_owner(getattr(self.agent, "job_owner", ""))
        except Exception:
            pass


def _live_checkpoint_ids() -> set:
    """The checkpoint id of every session live in this process."""
    with _live_managers_lock:
        managers = list(_live_managers)
    return {s.checkpoint_id for m in managers for s in m.snapshot()}


register_live_checkpoint_ids(_live_checkpoint_ids)


class SessionManager:
    """Registry of live coder sessions, keyed by id."""

    def __init__(self) -> None:
        self._sessions: dict[str, CoderSession] = {}
        self._lock = threading.Lock()
        self._reaping = False
        self._watching = False
        self._keystore_unreadable = False
        with _live_managers_lock:
            _live_managers.add(self)
        from localm import auth
        auth.add_revoke_listener(_end_sessions_of_revoked_key)

    def create(self, session: CoderSession) -> CoderSession:
        with self._lock:
            self._sessions[session.id] = session
        if session.key_hash:
            self._start_key_watch()
        return session

    def end_sessions_of_key(self, key_hash: Optional[str]) -> list[str]:
        """Close and remove every session created by the keystore key with
        sha256 *key_hash*, or by any keystore key when *key_hash* is None.
        Returns the ids ended."""
        with self._lock:
            ids = [s.id for s in self._sessions.values()
                   if s.key_hash and (key_hash is None or s.key_hash == key_hash)]
        return self._end_for_key(ids)

    def _end_for_key(self, ids: list[str]) -> list[str]:
        ended = []
        for session_id in ids:
            session = self.remove(session_id)
            if session is not None:
                ended.append(session_id)
                # Kept jobs of a session whose key is gone stop too.
                owner = getattr(getattr(session, "agent", None), "job_owner", None)
                if owner:
                    try:
                        from .jobctl import log_stopped, release
                        log_stopped(release(owner, include_kept=True),
                                    f"session {session_id}, whose key was revoked, expired or lost a right")
                    except Exception:
                        from localm.debuglog import logger
                        logger.warning("coder: stopping the kept jobs of session %s "
                                       "failed", session_id, exc_info=True)
        if ended:
            from localm.debuglog import logger
            logger.info("coder: ended %d session(s) whose key was revoked, "
                        "expired or lost a right", len(ended))
        return ended

    def end_sessions_of_dead_keys(self) -> list[str]:
        """Close and remove every session whose creating keystore key is no
        longer live (revoked, removed or expired) or lost a right it had then
        (``auth.key_hash_live_checked``). A keystore that cannot be read ends
        nothing; the first such call of an outage is logged at WARNING, later
        ones in the same outage are not, and the first call that reads the
        keystore again logs one INFO line. Returns the ids ended."""
        from localm import auth
        from localm.debuglog import logger
        with self._lock:
            held = [(s.id, s.key_hash, getattr(s, "key_cuts", None))
                    for s in self._sessions.values() if s.key_hash]
        ended: list[str] = []
        for session_id, key_hash, cuts in held:
            live = auth.key_hash_live_checked(key_hash, cuts)
            if live is None:
                if not self._keystore_unreadable:
                    self._keystore_unreadable = True
                    logger.warning("coder: the keystore could not be read, so the "
                                   "keys of live sessions are not checked until it "
                                   "can be read again")
                return ended
            if self._keystore_unreadable:
                self._keystore_unreadable = False
                logger.info("coder: the keystore can be read again; the keys of "
                            "live sessions are checked again")
            if not live:
                ended.extend(self._end_for_key([session_id]))
        return ended

    def _start_key_watch(self) -> None:
        """Start the daemon thread that runs :meth:`end_sessions_of_dead_keys`
        every ``_KEY_WATCH_SECONDS`` while a key-created session is live; it
        exits when none is. Does nothing when it already runs."""
        with self._lock:
            if self._watching:
                return
            self._watching = True

        def _run() -> None:
            from localm.debuglog import logger
            while True:
                time.sleep(_KEY_WATCH_SECONDS)
                try:
                    self.end_sessions_of_dead_keys()
                except Exception:
                    logger.warning("coder: checking the keys of live sessions "
                                   "failed", exc_info=True)
                with self._lock:
                    if not any(s.key_hash for s in self._sessions.values()):
                        self._watching = False
                        return

        try:
            threading.Thread(target=_run, name="coder-key-watch", daemon=True).start()
        except Exception:
            with self._lock:
                self._watching = False
            from localm.debuglog import logger
            logger.warning("coder: could not start the session key watch; a "
                           "revoked key's sessions end only on an in-process "
                           "revoke", exc_info=True)

    def follow_model_rename(self, old_name: str, new_name: str) -> None:
        """Tell every live session that a model was renamed."""
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            session.follow_model_rename(old_name, new_name)

    def get(self, session_id: str) -> Optional[CoderSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def find_by_cwd(self, cwd: Path, *,
                    principal: Optional[str] = None) -> Optional[CoderSession]:
        """A live session already running in *cwd*, scoped to *principal* the
        same way :meth:`list` scopes a non-owner caller's view (never let one
        principal's "already open" check see another principal's session).
        Used to refuse opening a second concurrent session for a directory
        that already has one running - the GUI's own dormant-session rail is
        a snapshot, not live, so nothing else stops a resumed session from
        being resumed again while its first instance is still open."""
        with self._lock:
            for s in self._sessions.values():
                if s.cwd == cwd and s.principal == principal:
                    return s
        return None

    def list(self, *, principal: Optional[str] = None, is_owner: bool = True,
             reap: bool = True) -> list:
        """Session summaries. The owner sees all; a scoped caller (is_owner=False)
        sees only the sessions matching its *principal* - so a handed-out key
        cannot enumerate the owner's sessions.

        With *reap* (the default) idle sessions are closed first, which blocks
        for as long as their close() takes. A caller on the event loop passes
        ``reap=False`` and calls :meth:`reap_idle_in_background` instead."""
        if reap:
            self.reap_idle()
        with self._lock:
            sessions = list(self._sessions.values())
        if not is_owner:
            sessions = [s for s in sessions if s.principal == principal]
        return [s.info() for s in sorted(sessions, key=lambda s: s.created_at)]

    def snapshot(self) -> list:
        """Every live session, for every principal. Unlike :meth:`list`, this
        never reaps an idle session."""
        with self._lock:
            return list(self._sessions.values())

    def remove(self, session_id: str) -> Optional[CoderSession]:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.close()
        return session

    def _idle_ids(self, max_idle_s: float, now: Optional[float] = None) -> list[str]:
        """Ids of the sessions :meth:`reap_idle` would close."""
        now = time.time() if now is None else now
        with self._lock:
            return [s.id for s in self._sessions.values()
                    if not s.busy and (now - s.last_activity_at) > max_idle_s
                    and not s.holds_job_card()]

    def reap_idle(self, *, max_idle_s: float = _IDLE_REAP_SECONDS,
                 now: Optional[float] = None) -> list[str]:
        """Close and remove sessions that have been idle (no ``_push()``
        activity, and not BUSY) for more than *max_idle_s*. Returns the ids
        reaped.

        A GUI session abandoned without an explicit DELETE (a closed tab, a
        killed server) otherwise never triggers close(), so it never writes the
        "session ended" audit record (audit.py). Called opportunistically from
        list(), which the GUI already polls to render the sidebar, so it needs
        no background timer.

        A BUSY session is never reaped regardless of *last_activity_at*: a
        long-running task may not have pushed a new event recently. Only
        send_message()'s "started"/"queued" gate and close() decide when a busy
        session ends."""
        now = time.time() if now is None else now
        reaped = []
        for session_id in self._idle_ids(max_idle_s, now):
            with self._lock:
                session = self._sessions.get(session_id)
                if (session is None or session.busy
                        or (now - session.last_activity_at) <= max_idle_s
                        or session.holds_job_card()):
                    continue
                del self._sessions[session_id]
            session.close()
            reaped.append(session_id)
        return reaped

    def reap_idle_in_background(self) -> bool:
        """Run :meth:`reap_idle` on a daemon thread and return at once. False
        when no session is idle, or a reap started earlier is still running; in
        either case nothing starts. Never raises."""
        if not self._idle_ids(_IDLE_REAP_SECONDS):
            return False
        with self._lock:
            if self._reaping:
                return False
            self._reaping = True

        def _run() -> None:
            try:
                self.reap_idle()
            except Exception:
                from localm.debuglog import logger
                logger.warning("coder: reaping idle sessions failed", exc_info=True)
            finally:
                with self._lock:
                    self._reaping = False

        try:
            threading.Thread(target=_run, name="coder-reap-idle", daemon=True).start()
        except Exception:
            with self._lock:
                self._reaping = False
            from localm.debuglog import logger
            logger.warning("coder: could not start the idle-session reaper",
                           exc_info=True)
            return False
        return True

    def close_all(self) -> int:
        """Remove and close every session. Returns how many closed. A session
        whose close() raises is logged at WARNING and the rest still close."""
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        closed = 0
        for s in sessions:
            try:
                s.close()
                closed += 1
            except Exception:
                from localm.debuglog import logger
                logger.warning("coder: closing session %s failed",
                               getattr(s, "id", "?"), exc_info=True)
        return closed


def _end_sessions_of_revoked_key(key_hash: Optional[str]) -> None:
    """Revoke listener (``auth.add_revoke_listener``): end, in every live
    SessionManager, the sessions created by the revoked key (*key_hash*), or by
    any keystore key when *key_hash* is None."""
    with _live_managers_lock:
        managers = list(_live_managers)
    for mgr in managers:
        mgr.end_sessions_of_key(key_hash)


def stop_all_live_sessions() -> int:
    """End every live session of every SessionManager in this process, for the
    coder plugin's ``unregister()`` (plugin disable / uninstall).

    Each session is removed from its manager and its agent is told to stop
    before this returns; the rest of ``close()`` (checkpoint, audit close, the
    session's browser) finishes on a daemon thread, so the caller never waits
    on it. A session whose stop or close raises is logged at WARNING and the
    others still end. Returns how many sessions were removed."""
    from localm.debuglog import logger
    with _live_managers_lock:
        managers = list(_live_managers)
    sessions: list[CoderSession] = []
    for manager in managers:
        with manager._lock:
            sessions.extend(manager._sessions.values())
            manager._sessions.clear()
    for s in sessions:
        try:
            s.stop()
        except Exception:
            logger.warning("coder: stopping session %s failed",
                           getattr(s, "id", "?"), exc_info=True)

    def _close() -> None:
        for s in sessions:
            try:
                s.close()
            except Exception:
                logger.warning("coder: closing session %s failed",
                               getattr(s, "id", "?"), exc_info=True)

    if sessions:
        worker = threading.Thread(target=_close, name="coder-sessions-disable-close",
                                  daemon=True)
        with _live_managers_lock:
            _closing_threads[:] = [t for t in _closing_threads if t.is_alive()]
            _closing_threads.append(worker)
        worker.start()
    return len(sessions)


def exit_extra_wait_s() -> float:
    """The seconds a stop needs beyond ``instances.STOP_TIMEOUT_S``: the lessons
    of live coder sessions are distilled before the model unloads, and pooled
    MCP servers are stopped. 0.0 with neither."""
    with _live_managers_lock:
        managers = list(_live_managers)
    from .mcp import stop_budget_s
    if not any(m.snapshot() for m in managers):
        return stop_budget_s()
    return _EXIT_LESSON_BUDGET_S + stop_budget_s()


from localm import instances as _instances  # noqa: E402

_instances.register_extra_wait("close_all_for_exit", exit_extra_wait_s)


def close_all_for_exit(timeout_s: Optional[float] = None,
                       lesson_timeout_s: Optional[float] = None) -> int:
    """Close the sessions of every SessionManager in this process, from the
    server's ``os._exit``/``os.execv`` exit paths.

    The closes run on a daemon thread; this waits at most *timeout_s* seconds
    (default ``_EXIT_CLOSE_BUDGET_S``) for them, and for any closes
    ``stop_all_live_sessions`` still has in flight, and logs at WARNING when
    they have not finished by then. It then waits at most *lesson_timeout_s*
    (default ``_EXIT_LESSON_BUDGET_S``) for the lessons the closes started to
    distil; a lesson still unfinished is skipped and named at INFO, before the
    caller unloads the model. Returns how many sessions had closed when it
    returned. Never raises."""
    budget = _EXIT_CLOSE_BUDGET_S if timeout_s is None else timeout_s
    lesson_budget = (_EXIT_LESSON_BUDGET_S if lesson_timeout_s is None
                     else lesson_timeout_s)
    closed = [0]
    try:
        with _live_managers_lock:
            managers = list(_live_managers)

        # Every session is told to stop before the first one is waited on, so
        # the runs wind down together inside the budget, not one after another.
        for manager in managers:
            for s in manager.snapshot():
                try:
                    s.stop()
                except Exception:
                    from localm.debuglog import logger
                    logger.warning("coder: stopping session %s at exit failed",
                                   getattr(s, "id", "?"), exc_info=True)

        def _close_managers() -> None:
            for manager in managers:
                try:
                    closed[0] += manager.close_all()
                except Exception:
                    from localm.debuglog import logger
                    logger.warning("coder: closing sessions at exit failed",
                                   exc_info=True)

        worker = threading.Thread(target=_close_managers,
                                  name="coder-sessions-exit-close", daemon=True)
        worker.start()
        deadline = time.monotonic() + budget
        worker.join(budget)
        with _live_managers_lock:
            pending = [t for t in _closing_threads if t.is_alive()]
        for t in pending:
            t.join(max(0.0, deadline - time.monotonic()))
        if worker.is_alive() or any(t.is_alive() for t in pending):
            from localm.debuglog import logger
            logger.warning("coder: live sessions were still closing after %.1fs "
                           "at exit; the exit goes ahead without them", budget)
        from .agent.session import finish_lessons_for_exit
        finish_lessons_for_exit(lesson_budget)
    except Exception:
        from localm.debuglog import logger
        logger.warning("coder: closing sessions at exit failed", exc_info=True)
    try:
        from .mcp import stop_pooled_servers
        stop_pooled_servers()
    except Exception:
        from localm.debuglog import logger
        logger.warning("coder: stopping MCP servers at exit failed", exc_info=True)
    return closed[0]


def follow_model_rename(old_name: str, new_name: str) -> None:
    """Tell every live session of every manager in this process that a model was
    renamed."""
    with _live_managers_lock:
        managers = list(_live_managers)
    for manager in managers:
        manager.follow_model_rename(old_name, new_name)
