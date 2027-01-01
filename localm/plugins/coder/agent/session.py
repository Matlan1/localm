# SPDX-License-Identifier: AGPL-3.0-or-later
"""Session lifecycle: history reset, system-prompt (re)build, cwd/reindex/memory
refresh, history save, and session close (audit close + episodic reflection +
the Markdown transcript). Mixed into Agent."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import localm.plugins.coder.agent as _agent
from localm.textguard import compose_join
from ..data_guard import project_path
from .. import project_checks
from ..backends.base import ModelSwitchUnsupported
from ..display import print_info
from ..episodes import ReflectionAbandoned
from ..memory import (
    UNTRUSTED_NOTES, cap_user_instructions, find_injected_memory_file, forget,
    notes_untrusted, remember,
)
from ..parser import results_follow, strip_calls_made
from ..prompts import build_subagent_system_prompt, build_system_prompt
from ..providers import in_payers_environment
from ..said import sent, words_of
from ..audit import SessionMode, unregister_coder_session_mode
from ..tools.git import ensure_private_state_ignored
from ..tools.interact import question_of

# Upper bound on how long the CLI's SYNCHRONOUS close-time reflection (see
# _maybe_store_episode) may hold the process open. An expired deadline is turned
# by _reflect_into_episode's own try/except into the same "reflection skipped"
# outcome as any other backend failure. GUI/web sessions background the call
# (on_event is not None below), so this cap does not apply to them.
_CLI_REFLECTION_DEADLINE_S = 30.0


class _Reflection:
    """One background close-time reflection that is still running."""

    def __init__(self, thread: threading.Thread, session_id: str,
                 abandoned: threading.Event) -> None:
        self.thread = thread
        self.session_id = session_id
        self.abandoned = abandoned


_reflections: list[_Reflection] = []
_reflections_lock = threading.Lock()
_abandoning = threading.Event()
_close_claim_lock = threading.Lock()


def _live_reflections() -> list[_Reflection]:
    with _reflections_lock:
        _reflections[:] = [r for r in _reflections
                           if r.thread.ident is None or r.thread.is_alive()]
        return list(_reflections)


def wait_for_reflections(deadline: float) -> list[str]:
    """Wait until the monotonic time *deadline* for the background reflections
    running now. Returns the checkpoint ids of those still running after it."""
    import time as _time
    live = _live_reflections()
    for r in live:
        r.thread.join(max(0.0, deadline - _time.monotonic()))
    return [r.session_id for r in live if r.thread.is_alive()]


def abandon_reflections() -> list[str]:
    """Tell every reflection still running that its lesson is skipped: its model
    call, when it returns or fails, ends in ``ReflectionAbandoned`` instead of a
    stored lesson. While the server is stopping, a session that closes later
    starts no reflection at all. Returns the checkpoint ids of those running."""
    _abandoning.set()
    live = _live_reflections()
    for r in live:
        r.abandoned.set()
    return [r.session_id for r in live]


def finish_lessons_for_exit(lesson_budget: float) -> list[str]:
    """Wait at most *lesson_budget* seconds for the lessons being distilled in
    the background, then skip every one still running (``abandon_reflections``):
    its model call ends in a skip, not a stored lesson, and while the process
    stops a session that closes later starts no reflection. A lesson still
    unfinished at the budget is named at INFO. Returns the checkpoint ids of the
    lessons that were still running when the budget ended. Call it before the
    model unloads."""
    import time as _time
    unfinished = wait_for_reflections(_time.monotonic() + lesson_budget)
    abandoned = abandon_reflections()
    if unfinished:
        from localm.debuglog import logger
        logger.info("coder: %d lesson(s) were still being distilled %.1fs after "
                    "the stop began (sessions %s); each is skipped unless "
                    "it finishes first", len(abandoned), lesson_budget,
                    ", ".join(unfinished))
    return unfinished


# Token cap of a reflection call (four short fields of a JSON object).
REFLECTION_MAX_TOKENS = 1024


def _reflection_complete(backend, abandoned: threading.Event | None,
                         deadline: float | None, failed: list):
    """The model call of a reflection: ``complete(prompt) -> reply`` for
    ``episodes.reflect_and_store``, on *backend*. Raises ``ReflectionAbandoned``
    when *abandoned* is set before or during the call, or when the process is
    stopping and the call fails or answers nothing. *deadline*, when not None,
    bounds the call in seconds (``TimeoutError``). An error of the call itself is
    appended to *failed* before it is raised."""
    from localm.textnorm import strip_think

    def _complete(prompt: str) -> str:
        def _call() -> str:
            # Thinking is off for the reflection (a short JSON summary). A
            # reply the token cap cut is logged with its token count.
            text = backend.chat([{"role": "user", "content": prompt}],
                                max_tokens=REFLECTION_MAX_TOKENS,
                                thinking=False) or ""
            if getattr(backend, "last_finish_reason", "") == "length":
                usage = getattr(backend, "last_usage", None)
                used = usage.get("completion_tokens") if isinstance(usage, dict) else None
                from localm.debuglog import logger
                logger.warning(
                    "reflection reply was cut by the token limit: %s tokens "
                    "generated, cap %d", used if used is not None else "unknown",
                    REFLECTION_MAX_TOKENS)
            return text

        if abandoned is not None:
            from localm.vram import MEDIA_CLOSING
            if abandoned.is_set():
                raise ReflectionAbandoned()
            try:
                text = _call()
            except Exception as e:
                if abandoned.is_set() or MEDIA_CLOSING.is_set():
                    raise ReflectionAbandoned() from None
                failed.append(e)
                raise
            answer = strip_think(text)
            if abandoned.is_set() or (MEDIA_CLOSING.is_set()
                                      and not answer.strip()):
                raise ReflectionAbandoned()
            return answer
        if deadline is None:
            try:
                return strip_think(_call())
            except Exception as e:
                failed.append(e)
                raise
        # Bounded: run the blocking HTTP/inference call off-thread and cap the
        # wait, so a slow or wedged backend cannot hold the CLI open.
        # reflect_and_store treats an exception from _complete as "no usable
        # reply" and, when the session had real tool/command errors, still stores
        # a thin failure episode from those (episodes.py), so a timeout costs the
        # model's prose, not the evidence. daemon=True: an expired deadline
        # abandons this thread rather than joining it, and it must never block
        # interpreter exit.
        holder: dict = {}

        def _target() -> None:
            try:
                holder["text"] = _call()
            except Exception as e:
                holder["error"] = e

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(deadline)
        if t.is_alive():
            error: Exception = TimeoutError(
                f"reflection did not finish within {deadline:.0f}s")
            failed.append(error)
            raise error
        if "error" in holder:
            failed.append(holder["error"])
            raise holder["error"]
        return strip_think(holder.get("text", ""))

    return _complete


class _SessionMixin:
    _activated_tools: frozenset
    _activated_lock: threading.Lock
    backend: Any
    # Called with the name of a model follow_loaded_model() took over.
    on_model_followed: Optional[Callable[[str], None]] = None

    if TYPE_CHECKING:
        # Set by Agent (core.py), which this class is mixed into.
        def _emit(self, event_type: str, **data) -> None: ...
        @property
        def stop_pending(self) -> bool: ...
        _session_tests: Any
        _failure_signature: dict
        def _data_hidden(self) -> Optional[Callable[[Path], bool]]: ...
        _changed_files: dict[str, dict]

        def _init_tool_hooks(self, cwd: Path) -> None: ...
        def _follow_project(self) -> None: ...

        def _call_schemas(self) -> dict: ...

        def _notes_apart(self) -> bool: ...
        def _writes_were_tested(self) -> None: ...
        parent: Any
        def _provider_record(self) -> Any: ...
        def save_checkpoint(self) -> bool: ...
        def get_todos(self) -> list[dict]: ...
        def set_todos(self, todos: list[dict]) -> None: ...

        _read_outside: bool

        @property
        def _checkpoint_path(self) -> Path: ...

        @property
        def tool_format(self) -> Any: ...

        @property
        def hidden_tools(self) -> frozenset: ...

        @property
        def refused_tools(self) -> frozenset: ...

        def rights_text(self) -> Optional[str]: ...

        _nothing_to_learn: bool

    def _keeps_something(self) -> bool:
        """Whether something of the conversation outlives :meth:`reset`: the task list, or
        a background job whose output can still be read."""
        from ..background import get_registry
        return bool(self.get_todos() or get_registry().list_status(owner=getattr(self, "job_owner", None)))

    def reset(self) -> None:
        """Clear conversation history. Allows answered with "a" end with it."""
        self._messages, self._answers = [], []
        self._read_outside = self._read_outside and self._keeps_something()
        self._session_allowed, self._always = set(), set()
        store = getattr(self, "_spill_store", None)
        if store is not None:
            store.clear()
        self._turns = 0
        self._task_start_turns = 0
        self._total_tokens = 0
        self._last_turn_tokens = 0
        self._compact_warned = False
        self._consecutive_errors.clear()
        self._failure_signature.clear()
        self._global_error_streak = 0
        self._reject_run = 0
        self._abort_no_progress = False
        self._write_window = None
        self._abort_write_loop = None
        self._breakers_nudged = set()
        self._reads_seen = {}
        self._plan_refusals = {}
        self._abort_plan_refused = None
        self._last_response_fp = ""
        self._loose_run_confirmed = False
        self._format_reminder_due = False
        self._repeat_response_count = 0
        # Cleared with them: the similarity breaker compares against this history,
        # so a new session must not trip on responses the user can no longer see.
        self._recent_finals = []
        self._last_run_ok = True
        # Cleared with it: a verdict about a run whose conversation has just been
        # dropped is not a verdict about anything. _loop re-arms this at the start
        # of every run as well.
        self._last_verify_state = None
        self._verify_unproven = ""
        self._session_tests.reset()
        # Clearing the conversation also drops the evidence a failure lesson would
        # be built from (history, error trace), so the session-level failure marker
        # goes with it and /clear leaves no close-time reflection armed.
        self._had_any_failure = False
        self._nothing_to_learn = False
        self._writes_were_tested()
        self._durable_notes = []
        self._pinned_requests = []
        self._pinned_requests_dropped = 0
        self.__dict__.pop("_provider_rec", None)
        self._usage_base = None
        self._compact_futile = False
        self._server_compacted = False
        self._review_task = ""
        self._request_text = ""
        self._error_trace.clear()
        self._shell_baseline_captured = False
        self._by_commands, self._files_seen, self._unrecorded, self._looks = {}, None, [], 2
        # The docs search_tools returned lived in the dropped conversation.
        with self._activated_lock:
            self._activated_tools = frozenset()
        self._git_baseline = None
        # A cleared conversation is a NEW session, not a continuation of whatever
        # this agent had resumed, so it gets its own checkpoint identity and title.
        # Without that, a later interruption would overwrite the checkpoint of the
        # session /clear just discarded.
        import uuid
        self._checkpoint_id = uuid.uuid4().hex[:12]
        self._session_title = ""
        # Nothing of the dropped conversation is finished or continued: the next
        # transcript and checkpoint must not carry its state.
        self.__dict__["_run_finished"] = False
        self.__dict__["_continues_finished"] = False

    def _rebuild_system_prompt(self) -> None:
        """Single source of truth for (re)building the system prompt.

        Every build and rebuild site goes through here so the kwargs cannot
        drift - notably the COMBINED external tool docs (mcp + plugin + skill)
        and the provenance flag. Rebuilding with only ``_mcp_docs`` would drop
        plugin tools and agent skills from the prompt after a reindex, memory
        reload or compaction.
        """
        self._system_prompt = build_system_prompt(
            self.cwd,
            agent_name=self.name,
            project_map=self._project_map,
            memory=self._notes_for_prompt(),
            model_name=getattr(self, "_family_id", self._model_name),  # family id, not the alias
            extra_tool_docs=compose_join("\n\n", [
                d for d in (self._mcp_docs, self._plugin_docs, self._skill_docs) if d
            ]),
            disabled_tools=self.disabled_tools,
            refused_tools=self.refused_tools,
            rights=self.rights_text(),
            untrusted_provenance=self._untrusted_provenance,
            custom_instructions=self._custom_instructions,
            role_brief=self._role_brief(),
            native_tools=getattr(self, "_native_tools_effective", False) is True,
            tool_format=self.tool_format,
            language_line="\n".join(filter(None, (
                self._language_line(),
                project_checks.MODEL_NOTE if project_checks.declined(self) else ""))),
        )

    def _notes_untrusted(self) -> bool:
        """Whether the project notes are to go to the model as information only,
        read from the folder now. A sub-agent follows the agent the user talks to."""
        root: Any = self
        while root.parent is not None:
            root = root.parent
        hooks = getattr(root, "_tool_hooks", None)
        return bool(hooks is not None and hooks.revoked) or notes_untrusted(root.cwd)

    def _notes_for_prompt(self) -> str:
        """The project notes as the system prompt carries them, "" when there are
        none or they go to the provider apart."""
        if not self._memory or self._notes_apart():
            return ""
        return (f"{UNTRUSTED_NOTES}\n\n{self._memory}" if self._notes_marked
                else self._memory)

    def _load_notes(self) -> None:
        """Read the project notes, their file and whether they are marked. These
        three change nowhere else. A changed mark, or first marked notes, starts
        the provider's record again. The caller rebuilds the prompt."""
        marked, had = self._notes_untrusted(), getattr(self, "_memory", "")
        notes_file = find_injected_memory_file(self.cwd)
        hidden = self._data_hidden()
        if hidden is not None and notes_file is not None and hidden(notes_file):
            self._memory, notes_file = "", None
        else:
            self._memory = _agent.load_memory(self.cwd)
        if marked != getattr(self, "_notes_marked", marked) or marked and not had:
            self._restart_record()
        self._notes_file = notes_file
        self._notes_marked = marked

    def _sync_notes(self) -> bool:
        """Load the notes again and rebuild the prompt when the folder's trust is
        not the one they were loaded with. Returns whether it was."""
        if self.parent is not None or self._notes_untrusted() == self._notes_marked:
            return False
        self._load_notes()
        self._rebuild_system_prompt()
        return True

    def notes_news(self) -> Optional[tuple[str, str, str]]:
        """project_notes brought up to date, or None when that was said last."""
        self._sync_notes()
        notes = self.project_notes()
        said, self._notes_said = getattr(self, "_notes_said", None), notes
        return notes if notes != said else None

    def project_notes(self) -> Optional[tuple[str, str, str]]:
        """What the model is given of the project notes, as ``(code, file, line)``,
        or None when it is given none. *code* is ``notes_given``, ``notes_info``
        (as information only) or ``notes_declined`` (the same, after a no)."""
        path = self._notes_file
        if path is None or not self._memory:
            return None
        name = (path.relative_to(self.cwd).as_posix()
                if path.is_relative_to(self.cwd) else path.name)
        if not self._notes_marked:
            return "notes_given", name, f"Project notes: {name} is given to the model."
        hooks = getattr(self, "_tool_hooks", None)
        no = hooks is not None and hooks.revoked
        return ("notes_declined" if no else "notes_info", name,
                f"Project notes: {name} is {'still ' if no else ''}given to the model, "
                "as information only.")

    def _language_line(self) -> str:
        """The project-language line of the system prompt, "" when none is known."""
        ctx = getattr(self, "language_context", None)
        if ctx is None:
            return ""
        try:
            return ctx.context_line()
        except Exception as e:                                 # noqa: BLE001
            from localm.debuglog import logger
            logger.warning("coder languages: no language line in the prompt: %s", e)
            return ""

    def _role_brief(self) -> str:
        """The role section for a spawned sub-agent; empty for a main agent.

        Built from the CURRENT disabled_tools so the advertised tool line tracks
        the narrowing that was actually applied, rather than the preset's ideal.
        """
        preset = getattr(self, "_role_preset", None)
        if preset is None:
            return ""
        return build_subagent_system_prompt(
            self.cwd,
            preset.name,
            model_name=getattr(self, "_family_id", self._model_name),
            disabled_tools=self.disabled_tools,
            mission=preset.mission,
        )

    def set_model(self, model: str) -> None:
        """Repoint this agent at a different model, in place.

        Raises ModelSwitchUnsupported, with nothing changed, when the backend
        has no set_model to repoint.

        Updates the backend, updates the agent's model name, family id
        (for family-specific prompt tuning), harness overrides, and rebuilds
        the system prompt so family-specific instructions are applied.

        gen_kwargs is rebuilt from the NEW model's profile plus only the
        caller-explicit keys recorded at construction (see
        _explicit_gen_kwargs), so a value the OLD model's profile filled in
        does not survive as if it had been chosen for the new one.
        The grammar-unsupported latches are cleared too, since they describe
        the backend that was loaded before this switch.
        """
        set_model_backend = getattr(self.backend, "set_model", None)
        if set_model_backend is None:
            raise ModelSwitchUnsupported(
                "This session's model server cannot switch models in place. "
                "Start a new session with the model you want.")
        set_model_backend(model)
        old_model = self._model_name
        self._model_name = model
        self._family_id = model
        try:
            from localm.model_manager import load_registry
            entry = load_registry().get(model) or {}
            src = entry.get("source", "") if isinstance(entry, dict) else ""
            if isinstance(src, str) and src.strip():
                self._family_id = f"{model} {src}"
        except Exception:
            pass
        from ..harness_profiles import agent_gen_overrides
        explicit = {k: self.gen_kwargs[k] for k in self._explicit_gen_kwargs
                    if k in self.gen_kwargs}
        self.gen_kwargs = {**agent_gen_overrides(model, getattr(self, "backend", None)),
                           **explicit}
        self._grammar_confirmed_unsupported = False
        self._lazy_grammar_confirmed_unsupported = False
        self._usage_base = None
        self._compact_futile = False
        self._rebuild_system_prompt()
        self._audit.notice(
            "model_switch", f"switched model {old_model} -> {model} at turn {self.turns}")

    def follow_loaded_model(self) -> bool:
        """Take over the model the server has in use now (``set_model``), when the
        backend follows it (``model_source``) and it is another one than this agent's.
        ``on_model_followed`` is then called with its name. While another model is being
        made that one (``model_changing``) this says so and waits, until a stop of the task.

        Returns False when a stop ended that wait, else True."""
        changing = getattr(self.backend, "model_changing", None)
        coming = changing() if callable(changing) else None
        if callable(changing) and isinstance(coming, str) and coming:
            self._emit("status", text=f"Waiting for {coming} to load",
                       code="waiting_for_model", args={"model": coming})
            while changing() and not self.stop_pending:
                time.sleep(0.1)
            if self.stop_pending:
                return False
        source = getattr(self.backend, "model_source", None)
        name = source() if callable(source) else None
        if not isinstance(name, str) or not name or name == self._model_name:
            return True
        self.set_model(name)
        if self.on_model_followed is not None:
            self.on_model_followed(name)
        return True

    @in_payers_environment
    def set_cwd(self, cwd: Path) -> None:
        """Point this session at another project directory (the REPL's /cd, and
        the GUI's cwd route). The new folder's tool hooks replace the old ones,
        with their own trust.

        THE CHECKPOINT MOVES WITH THE SESSION. A checkpoint is filed under
        ``<digest(cwd)>/<checkpoint_id>.json``, so changing the cwd changes
        where the NEXT save lands. The old file is migrated, keeping exactly one
        copy, where the session actually is; leaving it behind would give one
        conversation two resumable entries, the abandoned one frozen at the
        moment of the cd.

        The migration is best-effort: the cwd change has already been decided by
        the caller and does not fail because a stale file could not be moved. A
        failure is logged, and the old checkpoint stays where it was.
        """
        cwd = project_path(cwd)
        self._migrate_checkpoint(self.cwd, cwd)
        # An "a" answer was given for the old project; the new one asks again.
        self._session_allowed, self._always = set(), set()
        load_custom_instructions = _agent.load_custom_instructions
        moved = Path(cwd).resolve() != Path(self.cwd).resolve()
        if moved:           # what commands changed there is named with its whole path, but for a file in the new folder
            there, files = Path(cwd).resolve(), {Path(self.cwd).resolve() / f: f for f in {*self._by_commands} - {*self._changed_files}}
            self._by_commands = {(f.relative_to(there) if f.is_relative_to(there) else f).as_posix(): self._by_commands[was] for f, was in files.items()}
            self._files_seen, self._looks, self._shell_baseline_captured, self._git_baseline = None, 2, False, None
            self._session_tests.follow(cwd)
            for kept in ("_change_seen", "_found_for_all"):
                self.__dict__.pop(kept, None)
        self.cwd = cwd
        self._project_map = self._build_project_map(cwd)
        # An explicit --system override persists across a cwd change; otherwise
        # re-read the new cwd's .localcoder/system.md.
        self._custom_instructions = (
            cap_user_instructions(self._system_override)
            if self._system_override is not None
            else load_custom_instructions(cwd))
        self._init_tool_hooks(cwd)
        if moved and self.parent is None:
            self._follow_project()
        if moved:
            project_checks.follow_folder(self)
        self._load_notes()
        self._notes_said = None
        self._rebuild_system_prompt()
        self._restart_record()
        self._warn_injected_file_limits()
        hooks = getattr(self, "_tool_hooks", None)
        self._project_trust_loaded = bool(hooks is not None and hooks.trusted)

    def _migrate_checkpoint(self, old_cwd: Path, new_cwd: Path) -> None:
        """Move this session's own checkpoint file from *old_cwd*'s project
        directory to *new_cwd*'s. See set_cwd for why.

        Only ever touches THIS agent's own file (keyed on ``_checkpoint_id``),
        never the whole project directory, so a sibling session's checkpoint in
        the same project is left alone - the same scope clear_checkpoint keeps.
        """
        from .checkpoint import _checkpoint_path_for
        try:
            if Path(old_cwd).resolve() == Path(new_cwd).resolve():
                return
            src = _checkpoint_path_for(old_cwd, self._checkpoint_id)
            if not src.is_file():
                return                       # nothing saved yet: nothing to move
            dst = _checkpoint_path_for(new_cwd, self._checkpoint_id)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)   # atomic within a filesystem; overwrites a stale dst
        except Exception as e:                                 # noqa: BLE001
            import logging
            logging.getLogger(__name__).warning(
                "coder: could not move this session's checkpoint from %s to %s "
                "(%s); the old copy stays where it is and this session's next "
                "save will start a new one under the new directory",
                old_cwd, new_cwd, e)

    def reindex(self) -> int:
        """Rebuild the full project map and regenerate the system prompt."""
        self._project_map = self._build_project_map(self.cwd)
        self._rebuild_system_prompt()
        self._restart_record()
        return self._project_map.file_count()

    def _warn_injected_file_limits(self) -> None:
        """Tell the user when project memory or user instructions did NOT go into
        the system prompt whole (over the injection budget, or unreadable).

        Both surfaces are used, because they have different channels:
        ``print_warning`` reaches the CLI (which registers no event sink, so
        ``_emit`` is a no-op there), and an ``info`` event reaches the GUI (which
        renders ``info`` and would drop an unknown ``warning`` type).

        Called from every site that (re)loads those files - at session start, on
        /remember and /forget, and on a cwd change.
        """
        print_warning = _agent.print_warning  # live: honour a patched print_warning
        for text in (_agent.memory_warning(self.cwd),
                     _agent.custom_instructions_warning(self.cwd,
                                                        self._system_override)):
            if text:
                print_warning(text)
                self._emit("info", text=text)

    def reload_memory(self) -> str:
        """Re-read the memory file from disk and rebuild the system prompt."""
        self._load_notes()
        self._rebuild_system_prompt()
        self._warn_injected_file_limits()
        return self._memory

    def remember(self, text: str) -> Path:
        """Append a bullet to the memory file and refresh the system prompt."""
        p = remember(self.cwd, text)
        self.reload_memory()
        record = self.__dict__.get("_provider_rec")
        if record is not None:
            record.instruct(f"The user added this to the project memory: {text}")
        return p

    def forget(self, pattern: str) -> tuple:
        """Remove matching bullets from the memory file and refresh the system prompt."""
        before = str(self._memory)
        p, n = forget(self.cwd, pattern)
        if n:
            self.reload_memory()
            self._forget_in_history(before)
        return p, n

    def _restart_record(self) -> None:
        """Have the provider's record start again with the next request."""
        record = self.__dict__.get("_provider_rec")
        if record is not None:
            record.invalidate()

    def _forget_in_history(self, before: str) -> None:
        """For a provider session: take the memory entries in *before* that are
        no longer in the memory out of the conversation, and start the record
        again."""
        if self._provider_record() is None:
            return
        kept = str(self._memory)
        gone = [line.lstrip("-* ").strip() for line in before.splitlines()
                if line.lstrip().startswith(("-", "*")) and line not in kept]

        def without(text: str) -> str:
            for entry in filter(None, gone):
                # a whole word, also right after a written \n, \t or \r
                text = re.sub(rf"(?:(?<!\w)|(?<=\\[ntr])){re.escape(entry)}(?!\w)",
                              "[forgotten]", text)
            return text

        for message in self._messages:
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = without(content)
            if message.get("ours"):
                message["ours"] = [without(text) for text in message["ours"]]
            if message.get("said"):
                message["said"] = [without(text) for text in message["said"]]
        self._session_title = without(self._session_title)
        # The text of _last_user_request; assigning that counts a new request.
        self.__dict__["_last_user_request_text"] = without(self.__dict__.get("_last_user_request_text", ""))
        for name in ("_pinned_requests", "_durable_notes", "_pending_undo_notes"):
            self.__dict__[name] = [without(text) for text in self.__dict__.get(name, ())]
        self.set_todos([{**t, "text": without(t["text"])} for t in self.get_todos()])
        if page := self.__dict__.get("page"):
            page.rewrite_shown(without)
        self._restart_record()
        # The saved session holds the text too.
        if self._checkpoint_path.is_file():
            self.save_checkpoint()

    def save_history(self, path: Path) -> None:
        """Write the conversation as JSON to *path*, creating its folder."""
        import json as _json
        from localm.storekit import save_text

        path.parent.mkdir(parents=True, exist_ok=True)
        save_text(path, _json.dumps([sent(m) for m in self._messages], indent=2, ensure_ascii=False))

    #: Why ``close`` could not write the transcript, else None.
    transcript_error: Optional[str] = None

    def close(self) -> Path | None:
        """
        Finalise the session.

        - Closes the audit log (``log`` and ``full`` modes).
        - Writes a Markdown transcript to ``.localcoder/sessions/`` in
          ``full`` mode, except for a restricted session.

        Returns the path of the Markdown file, or None. A transcript that cannot
        be written raises nothing: ``transcript_error`` then holds why.
        Called automatically by the CLI's ``finally`` block. Runs once: a
        later call returns None, so a session closed twice starts no second
        reflection and writes nothing to the closed audit file.
        """
        with _close_claim_lock:
            if getattr(self, "_close_claimed", False):
                return None
            self._close_claimed = True
        try:
            self._maybe_store_episode()
        finally:
            self._audit.close()
            if self.parent is None:
                unregister_coder_session_mode(self.mode)
        if self.mode == SessionMode.FULL and not getattr(self, "restricted", False):
            try:
                return self._write_session_markdown()
            except (OSError, ValueError) as e:
                self.transcript_error = str(e)
                from localm.debuglog import logger
                logger.warning("coder: the session transcript could not be written: %s", e)
        return None

    def _maybe_store_episode(self) -> None:
        """Distil this finished session into one episodic-memory record.

        Gated on the privacy contract: skipped in privacy mode and for restricted
        sessions, so no trace is written that the mode forbids. Fires when the
        session changed files (via the write-tool tracker, OR via run_shell detected
        against a git baseline), or when it FAILED (incomplete, or repeated tool /
        command errors) even with no file change. A clean read-only / no-op
        session adds nothing, and neither does one in which a task ended as not finished
        because "run nothing" was on: its result was not seen. GUI/web sessions (event sink,
        still-running server) run the reflection in a background thread so the model
        call never blocks the close path / event loop; CLI runs reflect synchronously
        because the process is about to exit and a daemon thread might not finish.
        """
        if not self._episodic or self._episode_store is None:
            return
        if self.mode == SessionMode.PRIVACY or self.restricted or self._nothing_to_learn:
            return
        changed = self.changed_files()
        changed = [f for f in changed if not f.get("captured")]
        diff_override = None
        if not changed:
            # run_shell writes (git apply, formatters, codegen) are invisible to
            # the write-tool tracker; recover them from git so a shell-driven
            # session still reflects.
            changed, git_diff = self._detect_shell_changes()
            if changed:
                diff_override = git_diff
        # A failure with no file change (an investigation-only or
        # failed-before-first-write session) still stores an episode, but the bar
        # is a run that ACTUALLY failed to finish. Two things are not failures:
        #  - a bare tool-error count: incidental failures (a missing read_file, a
        #    failed grep) carry no lesson, and a genuinely broken run trips
        #    max_turns or a circuit breaker (_GLOBAL_ERROR_ABORT /
        #    _REPEAT_RESPONSE_ABORT / the per-tool streak), each of which already
        #    clears _last_run_ok.
        #  - a USER-initiated stop.
        # The question is "did ANY run this session fail", not just the last one:
        # _last_run_ok is per-run (re-armed at the start of every _loop), while
        # _had_any_failure is _loop's session-level record. The second term keeps
        # the answer right when _last_run_ok is set outside _loop, where a not-ok
        # current state is itself the failure.
        # The user-stop guard scopes to that SECOND term ONLY: _user_stopped is
        # per-run exactly like _last_run_ok, so the pair describes THIS run, while
        # _had_any_failure already excludes stops at the point it is written
        # (_loop's finally). Spread over the whole disjunction it would discard
        # every earlier failure whenever the last run was stopped.
        had_failure = self._had_any_failure or (
            not self._last_run_ok and not self._user_stopped)
        if not changed and not had_failure:
            return
        if self.cancelled:
            return
        in_background = self.reflect_in_background
        if in_background is None:
            in_background = self.on_event is not None
        if in_background:
            from localm.vram import MEDIA_CLOSING, PROCESS_ENDING
            if _abandoning.is_set() and (MEDIA_CLOSING.is_set()
                                         or PROCESS_ENDING.is_set()):
                from localm.debuglog import logger
                logger.info("episodic memory: the lesson of session %s was not "
                            "written; the server is stopping", self._checkpoint_id)
                return
            import time as _time

            from .. import pending_lessons
            ended = _time.time()
            pending = pending_lessons.write(
                cwd=self.cwd, ts=ended, payer=self._payer_key_hash(),
                **self._reflection_input(changed, diff_override))
            abandoned = threading.Event()
            thread = threading.Thread(
                target=self._reflect_into_episode, args=(changed,),
                kwargs={"diff_override": diff_override, "abandoned": abandoned,
                        "pending": pending, "ended": ended},
                daemon=True)
            with _reflections_lock:
                _reflections.append(_Reflection(thread, self._checkpoint_id, abandoned))
                thread.start()
        else:
            # The process is about to exit, so this runs SYNCHRONOUSLY; the wait
            # is announced and capped rather than silent and unbounded.
            print_info("Reflecting on this session before exiting...")
            self._reflect_into_episode(
                changed, diff_override=diff_override,
                deadline=_CLI_REFLECTION_DEADLINE_S)

    def _payer_key_hash(self) -> str:
        """The LocaLM key this agent's provider spending is for, "" for the owner."""
        return getattr(getattr(self, "payer", None), "key_hash", None) or ""

    def _start_pending_lessons(self) -> None:
        """The first episodic agent of the process distils, on a background
        thread with this agent's backend, the lessons an earlier process left
        pending (:mod:`..pending_lessons`). The thread is a reflection like any
        other: a stop waits for it for a while and then abandons it."""
        try:
            from .. import pending_lessons
            abandoned = threading.Event()
            complete = _reflection_complete(self.backend, abandoned, None, [])
            from ..providers import by_base_url
            thread = pending_lessons.start_recovery(
                complete, abandoned, payer=self._payer_key_hash(),
                paid=by_base_url(getattr(self.backend, "_base_url", "")) is not None)
            if thread is None:
                return
            with _reflections_lock:
                _reflections.append(_Reflection(thread, "pending-lessons", abandoned))
                thread.start()
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("episodic memory: the lessons left pending by an earlier "
                           "run could not be started (%s)", e)

    def _reflection_input(self, changed: list, diff_override=None) -> dict:
        """What the close-time reflection reads, for the changes *changed*:
        ``task``, ``diff``, ``outcome``, ``files``, ``turns`` and ``errors``.
        *diff_override* supplies the work-log diff when the changes were detected
        outside the write-tool tracker (e.g. run_shell writes via git); None means
        use the tracker's cumulative session_diff()."""
        files = [c.get("path") for c in changed if c.get("path")]
        task = self._episode_task or next(
            (m.get("content", "") for m in self._messages
             if m.get("role") == "user"), "")
        # The per-run flag, not the session-level one used by the trigger in
        # _maybe_store_episode: this records how the session ENDED ("did not
        # complete" vs "completed with errors"). A session that failed and then
        # recovered completed; its failure is carried by what_failed.
        outcome = "ok" if self._last_run_ok else "incomplete"
        diff = diff_override if diff_override is not None else self.session_diff()
        # Real evidence of what went wrong, so the reflection can fill
        # what_failed instead of restating the diff.
        errors = "\\n".join(self._error_trace)
        return {"task": task, "diff": diff, "outcome": outcome, "files": files,
                "turns": self.turns, "errors": errors}

    def _reflect_into_episode(self, changed: list, diff_override=None,
                              deadline: float | None = None,
                              abandoned: threading.Event | None = None,
                              pending: Path | None = None,
                              ended: float | None = None) -> None:
        """Build and store one episode for this session (best-effort).

        *diff_override* supplies the work-log diff when the changes were detected
        outside the write-tool tracker (e.g. run_shell writes via git); None means
        use the tracker's cumulative session_diff(). *deadline* bounds the model
        call itself (seconds); None means unbounded, which is correct for the
        GUI/web path, since it already runs this off a daemon thread with nobody
        waiting on it. The CLI caller always passes one. *abandoned*, set while
        the model call runs, ends the reflection with a logged skip. *pending* is
        the lesson's kept input (:mod:`..pending_lessons`): deleted once the lesson
        is settled, kept when the model call failed or the reflection was
        abandoned. *ended* is when the session ended, by default now."""
        print_warning = _agent.print_warning  # live: honour a patched agent.print_warning
        try:
            import time as _time

            from .. import pending_lessons
            from ..episodes import reflect_and_store
            failed: list = []
            reflect_and_store(
                self._episode_store, **self._reflection_input(changed, diff_override),
                complete=_reflection_complete(self.backend, abandoned, deadline,
                                              failed),
                ts=ended or _time.time())
            if not failed:
                pending_lessons.discard(pending)
        except ReflectionAbandoned:
            from localm.debuglog import logger
            logger.info("episodic memory: the lesson of session %s was not written; "
                        "the server stopped before its reflection finished",
                        self._checkpoint_id)
        except Exception as e:
            print_warning("episodic memory: reflection skipped (%s)" % e)

    def session_markdown_path(self, ts_label: str) -> Path:
        """The transcript file ``_write_session_markdown`` writes for the time
        *ts_label* (``YYYY-MM-DD_HHMMSS``)."""
        return (self.cwd / ".localcoder" / "sessions"
                / f"{ts_label}_{self._checkpoint_id}.md")

    def _write_session_markdown(self, out_path: Path | None = None) -> Path:
        """
        Write a human-readable Markdown transcript of the session to *out_path*,
        or to ``.localcoder/sessions/<YYYY-MM-DD_HHMMSS>_<checkpoint id>.md``
        inside the project working directory.

        Tool-result messages (which are large XML blobs) are skipped. Of a user message
        what the person typed and what LocaLM wrote each stand under their name.
        Tool calls embedded in assistant messages are extracted and listed
        as bullet points.
        """
        import time as _time

        ts_label = _time.strftime("%Y-%m-%d_%H%M%S")
        ts_human = _time.strftime("%Y-%m-%d %H:%M:%S")

        in_sessions = out_path is None or (
            out_path.parent == self.session_markdown_path(ts_label).parent)
        if out_path is None:
            out_path = self.session_markdown_path(ts_label)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if in_sessions:
            ensure_private_state_ignored(self.cwd)

        tokens_line = (
            f"**Tokens (billed est.)**: ~{self._total_tokens:,}  "
            if self._total_tokens
            else ""
        )

        lines: list[str] = [
            f"# localcoder Session - {ts_human}",
            "",
            f"**Model**: {self._model_name or 'unknown'}  ",
            f"**Working directory**: {self.cwd}  ",
            f"**Turns**: {self._turns}  ",
        ]
        if tokens_line:
            lines.append(tokens_line)
        if self.__dict__.get("_continues_finished"):
            lines.append("**Continues**: a finished run  ")
        lines += ["", "---", ""]

        # tool_names mirrors the live agentic loop's own gate (loop.py's _loop
        # passes the same expression to parse_tool_calls), so the name-gated
        # json/bare-JSON call shapes are recognised here as they were when the
        # model called them. Computed once, not per message: neither operand
        # changes while this method runs.
        tool_names = set(_agent.TOOL_REGISTRY) - self.hidden_tools
        schemas = self._call_schemas()

        # The transcript strips every recognised tool-call shape with the
        # PARSER's own strip_calls_made, a strict superset of an
        # strip_xml_tool_calls-only splitter: it also recognises the fenced
        # json/tool_call and bare top-level JSON shapes parse_tool_calls does, so
        # a call written in one of those is summarised rather than surviving as
        # raw fence markers or a raw JSON blob. A loosely written call that no
        # tool results follow did not run and stays in the text as written.
        for index, msg in enumerate(self._messages):
            role    = msg.get("role", "")
            content = msg.get("content", "")
            if not isinstance(content, str):
                # multipart - join text parts
                content = " ".join(
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict)
                )

            if role == "user":
                said, rest = words_of(msg, content)
                for who, text in [*(("You", text) for text in said), ("LocaLM to the model", rest)]:
                    if text:
                        lines += [f"**{who}**: {text[:2000]}", "", "---", ""]
                continue

            if role == "assistant":
                # Strip tool_call blocks and extract summaries
                calls, clean, malformed = strip_calls_made(
                    content, results_follow(self._messages, index),
                    tool_names=tool_names, schemas=schemas)
                clean = clean.strip()

                if clean:
                    lines.append(f"**{self.name}**: {clean[:2000]}")
                elif calls or malformed:
                    lines.append(f"**{self.name}**:")

                for call in calls:
                    args = call.args
                    # Show path/command arg if present, else first arg value
                    hint = (
                        args.get("path")
                        or args.get("command")
                        or args.get("url")
                        or (next(iter(args.values()), None) if args else None)
                    )
                    hint_str = f" `{str(hint)[:60]}`" if hint else ""
                    if question := question_of(call):
                        hint_str = " " + question.replace("\n", "\n    ")
                    lines.append(f"  - `{call.name}`{hint_str}")
                # A block that LOOKED like a tool call but whose JSON body never
                # parsed (loop.py's tool-call repair path persists the raw attempt
                # to history before the repair succeeds) gets a generic
                # placeholder, counted by strip_calls_made. Rendered after `calls`
                # in a separate pass, so a message mixing a validly parsed call
                # with a separate malformed block can list its bullets out of
                # strict textual order.
                for _ in range(malformed):
                    lines.append("  - (tool call)")

                lines.append("")

            lines.append("---")
            lines.append("")

        out_path.write_text("\n".join(lines), encoding="utf-8")
        return out_path
