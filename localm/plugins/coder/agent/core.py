# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Agent - the core agentic loop.

Flow per turn:
    1. Call the LLM with the current message history
    2. Parse the response for <tool_call> blocks
    3. If no tool calls -> final answer, break
    4. For each tool call: display, optionally confirm, execute, append result
    5. Repeat

The Agent class is assembled here from the concern mixins (loop / execution /
context / persistence / session); this module owns construction (__init__) and
the small shared-state accessors. The Agent class is used by the CLI (interactive
chat + single-task run_task) and by the spawn_agent tool (child agents).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

import localm.plugins.coder.agent as _agent
from localm.config import withheld_owner_keys
from localm.textguard import GuardedText, compose, compose_join, untrusted_span, written_out
from ..data_guard import near_path, project_path
from .. import data_guard
from ..backends.base import BaseLLMBackend
from ..display import print_info
from ..hooks import Objections
from ..indexer import ProjectMap
from ..patch_overlay import PatchOverlay
from ..providers import Payer, in_payers_environment
from ..tools import SAFE_RESTRICTED_TOOLS
from ..audit import AuditLogT, SessionMode, register_coder_session_mode
from .constants import EXECUTES_PROJECT_CODE, expand_shell_disable
from .loop import _LoopMixin
from .execution import _ExecutionMixin
from .context import _ContextMixin
from .persistence import _PersistenceMixin
from .planmode import INTERACTION_TOOLS, _PlanModeMixin
from .rights import _RightsMixin
from .run_nothing import _RunNothingMixin
from .session import _SessionMixin
from .tooldefs import _build_openai_tool_defs


_FOREIGN_SUMMARY_MAX = 160


def _foreign_summary(description) -> str:
    """The first line and sentence of a foreign tool's description, at most
    ``_FOREIGN_SUMMARY_MAX`` chars (a cut one ends in "...")."""
    text = str(description).strip().splitlines()[0] if str(description).strip() else ""
    text = text.split(". ")[0].rstrip(".")
    if len(text) > _FOREIGN_SUMMARY_MAX:
        text = text[:_FOREIGN_SUMMARY_MAX - 3].rstrip() + "..."
    return text


def cap_backend_session_mode(backend, mode) -> None:
    """Set ``backend.session_mode`` to the most private of its current value
    and *mode*, so a localm server records the backend's requests no less
    privately than *mode*. A backend without a ``session_mode`` attribute is
    left unchanged. An unknown *mode* or current value counts as privacy."""
    if not hasattr(backend, "session_mode"):
        return
    from localm.audit import most_private, parse_mode

    def _parse(value) -> SessionMode:
        try:
            return parse_mode(str(getattr(value, "value", value)))
        except ValueError:
            return SessionMode.PRIVACY

    modes = [_parse(mode)]
    current = getattr(backend, "session_mode", None)
    if current:
        modes.append(_parse(current))
    backend.session_mode = most_private(*modes).value


def _foreign_tool_docs(heading: str, names, registry) -> GuardedText:
    """*heading* followed by one ``- name: summary`` line per registered tool
    in *names*, as a ``GuardedText`` whose untrusted ranges cover each line's
    name and summary (they came from the MCP server or plugin). The summary is
    the description's first sentence, cut to ``_FOREIGN_SUMMARY_MAX`` chars; the
    full usage comes from search_tools or, when that is disabled, the tool's
    own catalogue block."""
    lines = [
        compose("- ", untrusted_span(f"{n}: {_foreign_summary(registry[n].description)}"))
        for n in names if n in registry
    ]
    return compose(heading, compose_join("\n", lines))


def _tagged_sink(sink: Callable[[dict], None], agent: str) -> Callable[[dict], None]:
    """*sink* with each event given an ``agent`` key of *agent*, unless the event
    already names one (a deeper sub-agent's)."""
    def forward(event: dict) -> None:
        sink({"agent": agent, **event})
    return forward


class Agent(
    _LoopMixin,
    _ExecutionMixin,
    _ContextMixin,
    _PersistenceMixin,
    _SessionMixin,
    _PlanModeMixin,
    _RunNothingMixin,
    _RightsMixin,
):
    """
    Stateful agentic loop.

    Parameters
    ----------
    backend:
        LLM backend (local or remote).
    cwd:
        Working directory for all file/shell operations.
    name:
        Display name (shown in the terminal and sub-agent logs).
    max_turns:
        The turn limit: the most LLM calls one task makes before the run asks
        the user for more turns (``turn_limit_asker``, or the terminal of an
        interactive run) or, with nobody to ask, ends. 0 is no limit.
    verbose:
        Print full tool outputs (not just summaries).
    auto_approve:
        Skip confirmation prompts for destructive tools.
    always_confirm:
        Set of tool names that always prompt for confirmation, even when
        ``auto_approve=True``.  Typical use: ``{"run_shell"}`` to auto-approve
        file writes but still gate shell execution.
    parent:
        Parent Agent when this instance is a sub-agent.
    interactive_tools:
        Offer ask_user and the plan-mode tools; otherwise they are disabled. A
        terminal session sets it, and a GUI session sets it with ask_user in
        *disabled_tools* (plan approval is an approval card there).
    schedules:
        ``coder.schedules.Schedules`` of a session whose user is asked about each
        job; schedule_job is offered only with it.
    server_side:
        True for an agent that runs inside the server (a GUI coder session, a
        scheduled job): a backend 401/403 fails the turn instead of asking for an
        API key on the server's console. A sub-agent inherits its parent's value.
    gen_kwargs:
        Extra kwargs forwarded to every LLM call (temperature, max_tokens, …).
    """

    def __init__(
        self,
        backend: BaseLLMBackend,
        cwd: Path,
        name: str = "localcoder",
        max_turns: int = 40,
        verbose: bool = False,
        auto_approve: bool = True,
        always_confirm: Optional[set] = None,
        dry_run: bool = False,
        patch_mode: bool = False,
        parent: Optional[Agent] = None,
        mode: SessionMode = SessionMode.PRIVACY,
        scope: Optional[str] = None,
        scope_inherited: bool = False,
        disabled_tools: Optional[frozenset] = None,
        restricted: bool = False,
        browser_enabled: bool = False,
        role: Optional[str] = None,
        inherited_skill_tools: Optional[frozenset] = None,
        self_verify: bool = True,
        verify_cmd=None,
        verify_max_retries: int = 2,
        turn_budget: Optional[int] = None,
        on_event=None,
        confirm_handler=None,
        custom_instructions: Optional[str] = None,
        interactive_tools: bool = False,
        schedules=None,
        server_side: bool = False,
        language_context=None,
        payer: Optional[Payer] = None,
        run_name: Optional[str] = None,
        hide_refused: bool = False,
        **gen_kwargs,
    ) -> None:
        # Live-attribute access, so a patched agent.load_memory /
        # load_custom_instructions / make_audit_log is honoured.
        load_custom_instructions = _agent.load_custom_instructions
        cap_user_instructions = _agent.cap_user_instructions
        make_audit_log = _agent.make_audit_log
        if restricted and data_guard.in_data_folder(cwd):
            raise data_guard.ProjectInDataFolder(data_guard.PROJECT_IN_DATA)
        self.backend        = backend
        cwd = project_path(cwd)
        self.cwd            = cwd
        self.name           = name
        from ..turn_limit import validate_max_turns
        self.max_turns      = max_turns = validate_max_turns(max_turns)
        # The running task's turn limit, None for none: max_turns when a task
        # starts, raised when the user gives the task more turns.
        self._task_turn_cap = max_turns or None
        # Asks the user for more turns when a non-interactive run of this
        # agent reaches its turn limit (see turn_limit.py); None: nobody to ask.
        self.turn_limit_asker: Any = None
        # Who is told how to raise the limit when a run ends at it with nobody
        # asked (turn_limit.raise_hint); a sub-agent always tells its parent.
        from ..turn_limit import FOR_USER
        self.turn_limit_reader: str = FOR_USER
        self.verbose        = verbose
        self._auto_approve  = auto_approve
        self.always_confirm = set(always_confirm or ())
        # What the project of the current folder adds to it, and what the user is told
        # about the project's settings (demands.py).
        self._project_confirm: frozenset = frozenset()
        self.demand_notes: list[str] = []
        self.kept_asks: frozenset = frozenset()     # those the settings no longer name
        self._lists: dict = {}                      # see _look_at_list
        self._lists_lock = threading.RLock()
        self._gone_asks: frozenset = frozenset()    # those that went in this run
        # What names_taken_off() returned for a change somebody said yes to, by the id of its
        # call. Read and changed under _lists_lock.
        self._names_said_off: dict[int, tuple[dict, frozenset]] = {}
        if parent is None:
            self._take_project_demands()
        self.dry_run        = dry_run
        # True only while _loop(interactive=True) runs, i.e. this session owns a
        # terminal a user can answer a confirmation on. Defaults False so a bare
        # Agent (or an unattended run_task) never claims a channel it lacks; set
        # by _loop. spawn_agent reads it to route a child's confirmations to the
        # parent's REAL channel instead of hard-denying them.
        self._interactive   = False
        # Capture writes as a unified diff instead of touching disk. Settable
        # here (the GUI session, which builds the Agent in one call) or assigned
        # afterwards (the CLI, whose --patch-mode carries a FILE path and so
        # checks truthiness of its own option, not this flag).
        self.patch_mode     = patch_mode
        self._patch_chunks: list[str] = [] # accumulated diffs when patch_mode=True
        self._patch_overlay = PatchOverlay(self.cwd)
        self.parent         = parent
        # Set when a tool result put untrusted content into this context; while
        # set (and taint_rearms_confirm), destructive, network and code-running
        # tools ask again. Cleared by the next user message.
        self._untrusted_in_context = False
        # The same for the whole conversation, and also set by a shell command that
        # reads from the network; only reset() takes it back. A job the coder
        # schedules waits for the user while it is set.
        self._read_outside = False
        self.taint_rearms_confirm = True
        # True lets network tools run without asking under net_mode "ask" when
        # this run has no confirm handler and is not interactive.
        self.unattended_network = False
        self.server_side    = bool(server_side or getattr(parent, "server_side", False))
        self.mode           = mode
        cap_backend_session_mode(backend, mode)
        # Publish this session's own cwd-resolved mode for debug_content_enabled()
        # (localm.debuglog) to see - it cannot resolve a project's own
        # .localcoder/config.toml privacy pin on its own (localm.audit.
        # register_coder_session_mode's docstring explains why). Only the
        # top-level agent registers: a child inherits the parent's mode rather
        # than resolving its own, so it would only double-count the same session.
        if parent is None:
            register_coder_session_mode(mode)
        self._scope         = scope        # optional glob filter on file-access tools
        # Whether _scope was INHERITED from the parent rather than chosen for
        # this agent. Only an inherited scope follows the parent's later
        # changes; an explicit one is a narrowing and is left alone. The
        # inherited VALUE is still copied above, so a child confines itself even
        # if the parent reference ever goes away: confinement must not depend on
        # an object outliving the child.
        self._scope_inherited = bool(scope_inherited)
        # Restricted = a shareable, non-owner coder session: locked to the
        # SAFE_RESTRICTED_TOOLS allowlist (read + confined edits, no execution,
        # network, env, or sub-agents) and given no external (MCP/plugin/skill)
        # tools. The effective disabled set is finalised after tool registration.
        self.restricted = restricted
        # Whether a call of this session met localm's data folder and was kept from it.
        self.left_data_out = False
        # What the run calls itself when it says what it may not do (rights.py).
        self.run_name = run_name or ("this sub-agent" if parent is not None else "this session")
        self.hide_refused = hide_refused
        # Whose Claude and OpenAI keys this agent may spend: its reviewer uses
        # no provider key without one, and a payer not allowed the owner's keys
        # keeps the server's provider variables out of the programs it starts.
        self.payer = payer
        self._provider_env_withheld = (payer is not None
                                       and not payer.may_use_owner_keys())
        # The project's languages and toolchains (toolchains.LanguageContext);
        # resolved on first use when the caller passed none.
        self._language_context = language_context
        # Browser automation is OFF unless the caller both holds the 'browser'
        # capability and has the setting switched on. tools/browser.py re-reads
        # this per call; _apply_browser_toolset removes the tools from the
        # model's schema when it is False.
        self.browser_enabled = bool(browser_enabled)
        # Tools removed from THIS session: hidden from the model and hard-refused
        # at dispatch so a minted scoped key cannot run them (RCE / data exfil).
        # Read through the disabled_tools property, which also hides every
        # mcp_* tool this agent did not register itself.
        self._mcp_tool_names: frozenset = frozenset()
        self.disabled_tools = expand_shell_disable(frozenset(disabled_tools or ()))
        if not interactive_tools:
            self.disabled_tools = self._disabled_tools | INTERACTION_TOOLS
        from ..schedules import jobs_active
        self.schedules = (schedules if schedules is not None and not (
            restricted or dry_run or patch_mode) and jobs_active() else None)
        if self.schedules is None:
            self.disabled_tools = self._disabled_tools | {"schedule_job"}
        # Sub-agent role preset (reviewer / researcher / test-writer): a focused
        # mission plus a narrowed toolset. Resolved here so an unknown name fails
        # at construction rather than silently running a full-capability child.
        # The narrowing itself is applied after tool registration, in
        # _apply_role_toolset, and is strictly subtractive - see roles.py.
        from ..roles import resolve_role
        self.role: Optional[str] = None
        self._role_preset = resolve_role(role)
        if self._role_preset is not None:
            self.role = self._role_preset.name
        self.self_verify    = self_verify  # nudge agent to verify code changes before finishing
        # The exit-code oracle: a shell string or an argv list the HARNESS runs
        # at the pre-done boundary, judging the task solely by its exit code
        # (see verify.py and loop.py's _run_verify_gate). None disables it,
        # which is the default - the one-shot CLI keeps using its own outer
        # --until loop (cli/goal.py), so nothing runs the check twice. Set by
        # an interactive REPL/GUI session, OR by tools/agents.py's
        # _isolated_verify_cmd for a worktree-isolated child spawned via
        # spawn_agent_background/dispatch_parallel - that child's diff lands
        # in a tree neither of those other two ever sees, so it needs its own.
        # A RESTRICTED session must never set it: those sessions have no
        # process execution at all (SAFE_RESTRICTED_TOOLS), and an oracle would
        # hand it straight back.
        self.verify_cmd     = None if restricted else verify_cmd
        # True once the user turned verification off (--no-verify, /verify off),
        # as opposed to it having no command because none was detected.
        self.verify_off     = getattr(parent, "verify_off", False) is True
        # State of project_checks.py. A sub-agent keeps its session's folder and
        # typed command; the answers and who to ask are on the top agent.
        self.checks_folder: Path = cwd if parent is None else parent.checks_folder
        self.typed_verify = getattr(parent, "typed_verify", None)
        self.checks_session: dict[str, bool] = {}
        self.checks_sdks: dict[str, list] = {}      # what the question of each answer named as downloads
        self.checks_asker: Any = None
        self.checks_unanswered = False
        # Who is asked whether files may be read from another computer, on the top agent:
        # a callable hook_trust.LinksQuestion -> (read, keep) or None; None: nobody to ask.
        self.links_asker: Any = None
        self.verify_max_retries = verify_max_retries
        # /goal in cli/repl.py routes each plain-text message through
        # cli/goal.py's _run_goal_loop instead of a single chat() turn, using
        # this command and iteration cap.
        self.goal_cmd: Any = None
        self.goal_detected = False      # goal_cmd is the project's own check (/goal auto)
        self.goal_max_iters: int = 5
        # Per-task turn budget for uncertainty escalation. None -> 2/3 of
        # max_turns, and no budget when there is no turn limit.
        if turn_budget is None and max_turns:
            turn_budget = max(3, (max_turns * 2) // 3)
        self.turn_budget = turn_budget
        # Structured event sink (GUI/web sessions). Called with a dict per event:
        # token, reasoning, tool_call, tool_result, turn, info. None -> terminal-only
        # display. "reasoning" is a thinking model's reasoning text, kept
        # separate from "token" - see _call_llm.
        self.on_event       = on_event
        # When True, a sub-agent's own events reach this agent's sink with an
        # "agent" key naming it ("a", "a/b" for a sub-agent of "a"); a sub-agent
        # inherits the setting. Set by the --output-format jsonl stream.
        self.share_child_events: bool = bool(getattr(parent, "share_child_events", False))
        self.event_agent: str = ""
        if (parent is not None and on_event is None and self.share_child_events
                and getattr(parent, "on_event", None) is not None):
            above = getattr(parent, "event_agent", "")
            self.event_agent = f"{above}/{name}" if above else name
            self.on_event = _tagged_sink(parent.on_event, self.event_agent)
        # A run without a live display or event sink reports each model
        # status and each tool call when True: to progress_sink when set,
        # otherwise to stderr.
        self.report_progress = False
        self.progress_sink: Optional[Callable[[str], None]] = None
        # Gets the lines about work in progress in place of progress_sink when set.
        self.work_sink: Optional[Callable[[str], None]] = None
        # External approval hook: Callable[[ToolCall], bool]. When set it is used
        # for destructive-tool confirmation instead of the terminal prompt, in
        # both interactive and non-interactive runs.
        self.confirm_handler = confirm_handler
        self._stop_requested = False
        # Sticky run cancellation: set once by cancel(), never cleared, and
        # read through the parent chain (see the cancelled property), so a
        # cancelled root cancels every child it spawned.
        self._cancel_event = threading.Event()
        self._cancel_reason: str = ""
        # Where the close-time episode reflection runs: True on a thread (a
        # long-lived host), False synchronously with a deadline (a process
        # about to exit), None to decide by whether an event sink is wired.
        self.reflect_in_background: Optional[bool] = None
        self.gen_kwargs     = gen_kwargs

        # Stable identity for THIS conversation's resume checkpoint: generated
        # fresh per Agent so two sessions in the same project never write the
        # same file, then overwritten by load_checkpoint() the moment this agent
        # resumes an existing one, so a later save_checkpoint() lands back in the
        # SAME file rather than minting a new one every turn.
        import uuid
        self._checkpoint_id: str = uuid.uuid4().hex[:12]
        # Stable identity for attributing BACKGROUND JOBS to this session (the
        # REPL's /bg, and the GUI's per-session background list). The job
        # registry is process-wide, so on a GUI server - many coder sessions in
        # one process - this is the only thing that can tell one session's
        # background work from another's.
        #
        # INHERITED from the parent, so a spawned sub-agent's background work
        # still belongs to the session that spawned it: otherwise a child's job
        # is attributed to a short-lived agent nobody can query and the parent's
        # /bg stops listing work it started.
        #
        # NOT _checkpoint_id: that one is overwritten by load_checkpoint() when a
        # conversation is resumed, so jobs started before and after a resume
        # would land under two different owners.
        self.job_owner: str = (getattr(parent, "job_owner", None)
                               or uuid.uuid4().hex[:12])
        # Where this run's background shell jobs live (jobctl.host_of): None
        # for this process, or a jobs_remote.RemoteJobs when a localm server
        # holds the jobs of a CLI run. job_choice is the run's own answer for
        # its jobs ("ask", "keep" or "stop", job_choices.py), None until the
        # user gives one for this session. Both inherited from the parent.
        self.job_host: Any = getattr(parent, "job_host", None)
        self.job_choice: Optional[str] = getattr(parent, "job_choice", None)
        # Whether someone can be asked about this run's background jobs: False
        # for an unattended run, None when the caller did not say.
        self.job_questions: Optional[bool] = getattr(parent, "job_questions", None)
        # Whose background jobs this run may name to its model in a localm
        # server (jobs_run.folder_jobs): jobctl.ANY for the owner, a key's
        # principal, or None when the caller is not known.
        self.job_viewer: Any = getattr(parent, "job_viewer", None)
        # The key (its hash) whose right to Knowledge the tools of tools/rag.py ask at each
        # call; None for the owner.
        self.knowledge_key: Optional[str] = getattr(parent, "knowledge_key", None)
        # The raw, pre-episodic-preamble text of this session's first task/
        # message - captured once in loop.py's run_task/chat, restored by
        # resume_checkpoint() so it survives a pause/resume. save_checkpoint()
        # turns it into a short display title (checkpoint._derive_title) for
        # a resume listing; kept RAW here rather than pre-truncated.
        self._session_title: str = ""

        # --- active-skill restriction (see _activate_skill / _skill_gate_denial) --
        # Initialised BEFORE anything can assign _last_user_request, whose property
        # setter below bumps the sequence.
        self._user_request_seq: int = 0
        self._active_skill_tools: Optional[frozenset] = None  # None = no restriction
        self._active_skill_names: list[str] = []
        self._active_skill_seq: int = -1
        self._skill_lock = threading.Lock()
        # A spawned child's inheritance of the parent's live skill restriction.
        # Held as the ALLOWLIST, not as a pre-computed disabled set: the child
        # registers its own MCP / plugin / skill tools during this __init__, so a
        # set computed at the spawn site would miss every one of them.
        self._inherited_skill_tools: Optional[frozenset] = (
            frozenset(inherited_skill_tools)
            if inherited_skill_tools is not None else None)

        self._messages: list[dict] = []
        self._turns: int = 0
        self._task_start_turns: int = 0   # session turn count when the current task started
        self._total_tokens: int = 0
        self._last_turn_tokens: int = 0   # tokens used in the most recently completed turn
        self._consecutive_errors: dict[str, int] = {}  # tool_name -> failure streak
        self._failure_signature: dict[str, str] = {}  # tool_name -> kind of its last syntax refusal
        self._abort_streak_tool: Optional[str] = None  # set when the circuit breaker trips
        self._global_error_streak: int = 0     # consecutive failed tool calls (ANY tool)
        self._abort_no_progress: bool = False  # set when the no-progress breaker trips
        # Per run: the write-loop window (execution._note_write_call), the target
        # it found looping, the breakers that already nudged the model, and the
        # reads whose text the model already has (execution._unchanged_read).
        self._write_window: Any = None
        self._abort_write_loop: Optional[tuple] = None
        self._breakers_nudged: set[str] = set()
        self._reads_seen: dict[tuple, tuple[str, int]] = {}
        self._plan_refusals: dict[str, int] = {}  # tool_name -> plan-mode refusals this run
        self._abort_plan_refused: Optional[str] = None  # set when they reach the limit
        self._last_response_fp: str = ""       # last LLM response (repeated-scaffold breaker)
        self._repeat_response_count: int = 0   # consecutive near-identical responses
        self._recent_finals: list[tuple] = []  # (reply, its calls, the message that answered it), newest last
        self._compact_warned: bool = False
        # Sticky, session-wide: latched True once the SERVER has authoritatively
        # refused a grammar-bearing request (see context._disable_grammar_on_
        # unsupported). Distinct from _force_tool_grammar, which is a one-shot
        # per-turn flag the escalation ladder sets/clears - this one never
        # re-arms.
        self._grammar_confirmed_unsupported: bool = False
        # The NARROWER sibling of the flag above, latched when the server refused
        # the LAZY (trigger-gated) form specifically. A backend that cannot
        # enforce a grammar from a trigger may still enforce one from the first
        # token, so this must NOT disable the forced rung - see
        # context._disable_grammar_on_unsupported.
        self._lazy_grammar_confirmed_unsupported: bool = False
        # Per-run: False when the LAST _loop failed (max_turns, a circuit breaker,
        # a stop). _loop re-arms it to True at the start of every run, so one bad
        # turn in a multi-turn session (REPL / GUI) does not mislabel every later
        # turn as a failure - the GUI reports this per turn ("ok" on the final
        # event) and the CLI turns it into an exit code.
        self._last_run_ok: bool = True
        # Per-run outcome of the exit-code oracle: "passed", "failed",
        # "inconclusive", or None when no check ran. A THIRD state: _last_run_ok
        # is a boolean and "the check could not run" is neither of its two
        # answers. Consumers that want "was this verified" read this;
        # _last_run_ok keeps meaning "did the run itself complete".
        self._last_verify_state: Optional[str] = None
        # Per-run: what the answer says when the newest check ended well and
        # proved nothing, "" otherwise.
        self._verify_unproven = ""
        # Per-run: the newest test run of this run (run_tests, or a run_shell
        # test command), as {"state", "detail"}; None when none ran.
        self._last_test_run: Optional[dict] = None
        self._tests_not_begun = ""         # why the last test command began no test
        self._checks_refused = False       # a check of the project was not allowed to run
        self._checks_declined: dict[str, str] = {}      # the checks the person said no to in this task, with that as a sentence part
        self._no_run_order = ""            # run_end.no_run_order of the request
        self._broke_off = ""               # why the run stopped before its end
        self._review_partial = ""          # what the newest review did not read
        self._hook_objections = Objections(self.cwd)
        self._run_end: Any = None          # run_end.RunEnd once the run has ended
        self._files_at_task_start: dict[str, int] = {}
        self._refused_tests: dict = {}     # test runs that got no yes in this task: why
        self._last_test_run_at = 0.0       # time.time() when it ended
        # Per-run: which tests failed, which the run wrote, and what a failing
        # test asserted (see session_tests.py).
        from ..session_tests import SessionTests
        self._session_tests = SessionTests(
            self.cwd, written=lambda: [f["path"] for f in self._written_files()])
        # Session-level: True once ANY run this session failed. The close-time
        # episodic reflection (session.py) needs the session-wide answer and
        # reads this one, so _last_run_ok being per-run does not narrow "did this
        # session fail" to "did the last run fail".
        self._had_any_failure: bool = False
        # True when the last _loop ended because the USER stopped it (Ctrl-C, or
        # declining "keep going?"), as opposed to a genuine failure (max_turns, a
        # circuit breaker). Both clear _last_run_ok, but only the latter carries
        # a lesson worth a close-time reflection.
        self._user_stopped: bool = False
        # Non-destructive tool threads abandoned at a parallel-batch deadline, as
        # (future, tool name). SESSION state, not per-batch: a tool that outran the
        # 120s batch deadline usually outlives the whole TURN too (a real test
        # suite does), so a per-call list would be empty again on the very next
        # turn and a destructive tool would launch straight into the
        # still-running peer.
        self._abandoned_peers: list = []
        # Approval questions of this agent waiting for an answer, and its lock.
        self._asks_open = 0
        self._asks_lock = threading.Lock()
        # Per-run: tool calls denied because they needed a confirmation the run
        # could not obtain, as (tool name, canonical args, reason). An entry is
        # removed when the identical call later runs. _loop re-arms it.
        self._denied_unconfirmed: list[tuple[str, str, str]] = []
        self._denied_lock = threading.Lock()
        # Monotonic counters the loop compares across a step: calls the user
        # refused at an approval prompt, and calls denied only because they were
        # not written in the <tool_call> format.
        self._user_declines = 0
        self._lenient_denials = 0
        # Keys the user answered "a" (always) for at an interactive prompt this
        # session: a tool name, or (tool, exact command) for shell-executing
        # tools. See _ExecutionMixin._session_allow_key.
        self._session_allowed: set = set()
        # What a question with a reason of its own was answered "always" for (asks.py), for
        # this agent and those below it. The top agent's count.
        self._always: set[tuple] = set()
        # Whether the caller may choose the web search services (the owner), and
        # the lock held while that question is asked. The top agent's count.
        self.may_choose_search = True
        self._search_lock = threading.Lock()
        # Full text of tool outputs too long to show, in memory only; read back
        # with read_output. One store per agent tree: a sub-agent shares its
        # parent's, so ids are unique and the size cap is one cap.
        from ..spill import SpillStore
        inherited = getattr(parent, "_spill_store", None) if parent is not None else None
        self._spill_store = (inherited if inherited is not None
                             else SpillStore(ctx_window=self._known_ctx_window))
        self._undo_stack: list[dict] = []
        # The diffs of the newest captured change (patch mode), one per file.
        self._captured: list[str] = []
        self._unverified_writes: set[str] = set()  # code files changed since last test run
        # Ids of the finished background jobs whose test run was taken in.
        self._test_jobs_read: set[str] = set()
        # Code files of the same kind that a check looked at without testing them.
        self._checked_untested: set[str] = set()
        # Changed-files tracker: rel path -> {original: bytes|None, writes: int,
        # last_tool: str}. The first-seen original is kept so session_diff()
        # can show the cumulative change, not just the last edit.
        self._changed_files: dict[str, dict] = {}
        # What changed while checks of the project ran, in no way a change of the agent: the name of the check, whether it
        # goes through the build, the rel paths. Those of the running task start at _checks_counted_from.
        self._changed_by_checks: list[tuple[str, bool, tuple[str, ...]]] = []
        self._checks_counted_from = 0
        # Notes the pre-compaction flush kept, oldest first; re-pinned into every
        # compaction summary verbatim (see context._compact_history).
        self._durable_notes: list[str] = []
        # User requests carried verbatim into every compaction summary.
        self._pinned_requests: list[str] = []
        self._pinned_requests_dropped: int = 0
        # Prompt token count of the last request and what it covered (see
        # _ContextMixin._record_prompt_usage).
        self._usage_base: Optional[tuple] = None
        # Set when compacting left the history over the high bound; summarising
        # is skipped until it is back under it.
        self._compact_futile: bool = False
        # Set when the server compacted the last request itself; the next turn
        # compacts the agent's own history.
        self._server_compacted: bool = False
        # Work done by ISOLATED children (their own git worktree), which is NOT
        # in _changed_files: it never touched this tree, and
        # merging its keys would fabricate diffs (keys are relative to the writing
        # agent's cwd, and session_diff re-resolves them against ours). Surfaced
        # as a separate labelled section in the human-facing views only.
        self._delegated: list = []
        # Bounded trace of tool/command failures this session, fed into the
        # close-time episode reflection so it can capture what_failed. Newest
        # kept, capped at _MAX_ERROR_TRACE.
        self._error_trace: list[str] = []
        # git change-detection baseline for the close-time episode: the set of
        # dirty paths captured just BEFORE the first run_shell, so run_shell writes
        # (git apply, formatters, codegen) the write-tool tracker never records can
        # be attributed to THIS session at close, without misattributing a
        # pre-existing dirty tree. None until captured / when cwd is not a git
        # work tree.
        self._shell_baseline_captured: bool = False
        self._git_baseline: Optional[frozenset] = None
        # What commands changed, with its content before, and the last look (_look_at_files).
        self._by_commands: dict[str, object] = {}
        self._files_seen: Optional[dict[str, object]] = None
        self._looks = 2             # how many more may tell nothing in this folder
        self._jobs_over: set = set()       # those the last look found ended
        # The names of the calls whose command may have written files that no look showed.
        self._unrecorded: list[str] = []
        # For the session record: shell commands run since the baseline above
        # that may have written files, and the paths read_file read this run.
        self._writing_commands: int = 0
        self._files_read: set[str] = set()
        # What the model answered about each loosely written call of the reply
        # being executed, and why one was not asked about, by id of the call;
        # empty outside a reply (see execution._loose_call_meant).
        self._loose_answers: dict[int, Optional[bool]] = {}
        self._loose_unasked: dict[int, str] = {}
        # Ids of the calls of that reply that were refused for their format or as
        # an example.
        self._loose_refused: set[int] = set()
        # The calls of this task that also stand in foreign text and were refused.
        self._refused_quotations: list = []
        # Calls that stand in text that did not come from the user: tool -> the
        # arguments of each, and whether some text held more than were read (see
        # context._note_foreign_text).
        self._foreign_calls: dict[str, list] = {}
        self._foreign_unread: set[str] = set()
        self._foreign_read: list[dict] = []
        # Ids of the calls of the reply being executed that localm answered
        # itself with an example call.
        self._answered_with_example: set[int] = set()
        # The user's own words in the message that is added next.
        self._typed_now = ""
        # What the person typed as answers since the last user message (see note_answer).
        self._answers: list[str] = []
        # Tools a forced turn may not name (see context._forced_call_grammar);
        # set and cleared with _force_tool_grammar.
        self._force_not: frozenset = frozenset()
        # The reply limit of the rest of this run once a reply was cut off in
        # a call (see loop._raise_reply_limit); None leaves it alone.
        self._reply_limit: Optional[int] = None
        # Whether the last cut-off note raised the reply limit within a known window.
        self._cut_raised_limit: bool = False
        # The raised limit before the last raise, the refusal that ends raising
        # (see loop._reply_limit_step_back), and the token counts of the reply
        # the loop read last.
        self._reply_limit_before: Optional[int] = None
        # The limit the cut reply was made under, at the last raise.
        self._reply_limit_hit: int = 0
        self._reply_ceiling: str = ""
        self._reply_usage: dict = {}
        # Mid-task steering: messages queued (possibly from another thread)
        # while the loop runs, delivered at the next turn boundary.
        self._queued_messages: list[tuple[str, str]] = []      # text, what was typed of it
        self._queue_lock = threading.Lock()
        # The model's own task list (tools/tasks.py). Held HERE, not in
        # _messages, so compaction cannot summarise the plan away, and written
        # into the resume checkpoint so it survives pause/resume. The lock guards
        # it against the parallel non-destructive tool batch (loop.py).
        self._todos: list[dict] = []
        self._todos_lock = threading.Lock()
        # Deferred tools search_tools has returned the full usage of this
        # session; a native-tools backend declares their schemas from then on.
        self._activated_tools: frozenset = frozenset()
        self._activated_lock = threading.Lock()
        self._model_name: str = getattr(backend, "model_id", "")
        # Family-detection identity: enrich the (possibly opaque) alias with its
        # registry source (e.g. "hf:google/gemma-4-4b") so family-specific prompt
        # tuning keys off the model's REAL identity, not the alias. Display and
        # logging still use the bare alias.
        self._family_id: str = self._model_name
        try:
            # The registry entry (not get_model_info, which returns a
            # (path, hint) tuple) carries "source".
            from localm.model_manager import load_registry
            _entry = load_registry().get(self._model_name) or {}
            _src = _entry.get("source", "") if isinstance(_entry, dict) else ""
            if isinstance(_src, str) and _src.strip():
                self._family_id = f"{self._model_name} {_src}"
        except Exception:
            pass
        # Caller-supplied gen kwargs, kept for set_model to reapply across a
        # later switch.
        self._explicit_gen_kwargs: frozenset = frozenset(self.gen_kwargs)
        # Per-model harness profile: fill gen-kwarg defaults the caller did not set
        # (e.g. a steadier temperature for a small model); explicit caller values win.
        # max_tokens is handled in the CLI, not here (see harness_profiles).
        from ..harness_profiles import agent_gen_overrides
        self.gen_kwargs = {**agent_gen_overrides(self._model_name, backend),
                           **self.gen_kwargs}
        self._audit: AuditLogT = make_audit_log(
            mode, label=name, session_id=self._checkpoint_id)
        self._project_map: ProjectMap = self._build_project_map(cwd)
        self._load_notes()
        # User-authored custom instructions: an explicit string (CLI
        # --system) overrides the .localcoder/system.md file; None means "read the
        # file". The override is kept so it survives a later set_cwd (file re-read
        # from the new cwd). Distinct from project memory above.
        self._system_override: Optional[str] = custom_instructions
        self._custom_instructions: str = (
            cap_user_instructions(custom_instructions) if custom_instructions is not None
            else load_custom_instructions(cwd))
        # Say so at startup when either file was too big to inject whole (or could
        # not be read), so a capped prompt is never a silent surprise.
        self._warn_injected_file_limits()

        self._init_episodic_memory(cwd)
        self._init_provenance()
        self._init_reviewer()

        # External tools (MCP, then plugins, then skills) are registered BEFORE the
        # system prompt is built so the model learns about them; each step warns and
        # continues on failure - external code must never break the agent. A
        # restricted session registers none of them: it starts no MCP server,
        # imports no plugin module and discovers no skill. The project's hooks
        # and MCP servers load first: MCP servers start only once trusted.
        self._init_tool_hooks(cwd)
        _hooks = self._tool_hooks
        self._project_trust_loaded: bool = bool(_hooks is not None and _hooks.trusted)
        with withheld_owner_keys(self._provider_env_withheld):
            self._init_mcp_tools(cwd)
        self._init_plugin_tools()
        self._init_skill_tools(cwd)
        # Unconditional, unlike the narrowings below: browser automation is off
        # by default, so this runs for every session and only leaves the tools
        # in place when the capability was granted.
        self._apply_browser_toolset()
        if self.restricted:
            self._apply_restricted_toolset()
        # AFTER restriction, and after every external tool has registered, so a
        # role narrows the COMPLETE registry (see _apply_role_toolset).
        if self._role_preset is not None:
            self._apply_role_toolset()
        # Same placement, same reason: a parent under an active skill's
        # allowed-tools must not be able to spawn a child that escapes it (see
        # _apply_inherited_skill_toolset).
        if self._inherited_skill_tools is not None:
            self._apply_inherited_skill_toolset()

        # After the toolset is final: tell the user, once, if their --scope does
        # not mean what they almost certainly think it means.
        self._notify_scope_does_not_confine_shell()

        # Single source of truth for the system prompt (see _rebuild_system_prompt);
        # every later rebuild goes through the same helper so the kwargs - notably
        # the COMBINED mcp+plugin+skill tool docs - cannot drift.
        self._system_prompt: str = ""
        with withheld_owner_keys(self._provider_env_withheld):
            self._rebuild_system_prompt()

        # Register OpenAI-format tool definitions when the backend supports it
        # (excluding any tool disabled for this session, and every deferred tool
        # search_tools has not activated). Each request also carries this
        # session's own list (_llm_kwargs), since a sub-agent shares the backend.
        if getattr(backend, "native_tools", False):
            backend.set_tools(self._native_tool_defs())

    # ------------------------------------------------------------------ #
    #  Inherited-from-the-parent state: READ LIVE, never snapshotted      #
    # ------------------------------------------------------------------ #
    #
    # A SUB-AGENT IS NOT A SEPARATE SESSION. It has no user of its own, no
    # confirmation channel of its own, and nothing can address it from outside;
    # the session that spawned it is the only thing a human can steer. So the
    # two settings a human revokes MID-RUN are read through the parent at every
    # dispatch instead of copied into the child once, so revoking auto-approve
    # or tightening a scope reaches a run already under way.

    @property
    def auto_approve(self) -> bool:
        """Whether destructive tools skip confirmation.

        A child can only ever be NARROWER than its parent: once the parent's
        approval is revoked the child's own True stops counting. It cannot work
        the other way round - a parent turning auto-approve back ON does not
        silently re-approve a child that was spawned without it, because the
        child's own value still has to be True as well.
        """
        if not self._auto_approve:
            return False
        parent = getattr(self, "parent", None)
        # Recursive through the property, so a grandchild is bounded by the whole
        # ancestor chain rather than only by its immediate parent.
        if parent is not None and not getattr(parent, "auto_approve", True):
            return False
        return True

    @auto_approve.setter
    def auto_approve(self, value: bool) -> None:
        self._auto_approve = bool(value)

    @property
    def language_context(self):
        """The session's ``toolchains.LanguageContext``.

        When none was passed in, it is resolved on first use from the project's
        ``.localcoder/config.toml`` (``language`` and a trusted
        ``[toolchains]``). A config toolchain that cannot be used is then left
        out and logged at WARNING; a caller that must refuse to start on it
        resolves the context itself first (``toolchains.resolve_context``)."""
        ctx = self.__dict__.get("_language_context")
        if ctx is not None:
            if Path(ctx.cwd) != Path(self.cwd):
                from ..toolchains import for_child
                ctx = for_child(ctx, near_path(self.cwd), self.restricted)
                self.__dict__["_language_context"] = ctx
            return ctx
        from ..toolchains import (LanguageSettings, ToolchainError, resolve_context,
                                  settings_from_config)
        from ..project_config import ProjectConfigUnreadable, load_project_config
        from localm.debuglog import logger
        try:
            langs, chains = settings_from_config(load_project_config(self.cwd))
        except (ProjectConfigUnreadable, ValueError) as e:
            logger.warning("coder languages: project config not used: %s", e)
            langs, chains = (), ()
        settings = LanguageSettings(config_languages=langs, config_toolchains=chains)
        try:
            ctx = resolve_context(self.cwd, settings, restricted=self.restricted)
        except ToolchainError as e:
            logger.warning("coder languages: %s; the project's [toolchains] entry is "
                           "not used", e)
            ctx = resolve_context(self.cwd, LanguageSettings(config_languages=langs),
                                  restricted=self.restricted)
        self.__dict__["_language_context"] = ctx
        return ctx

    @property
    def scope(self):
        """The glob confining the file tools, or None.

        A child that INHERITED its scope follows the parent's, live - so
        tightening a scope mid-run reaches work already in flight. A child given
        an EXPLICIT scope keeps it: an explicit child scope is a deliberate
        narrowing (see inherited_child_kwargs), and following the parent over it
        would widen the child, the one direction that must never happen.

        The inherited copy in ``_scope`` is the floor and is never discarded, so
        a child whose parent reference is gone still confines itself to whatever
        it inherited rather than silently becoming unscoped.
        """
        if self._scope_inherited:
            parent = getattr(self, "parent", None)
            if parent is not None:
                return parent.scope
        return self._scope

    @scope.setter
    def scope(self, value) -> None:
        self._scope = value

    #  Construction helpers (split out of __init__).

    def _init_episodic_memory(self, cwd: Path) -> None:
        # Episodic memory: recall lessons from past sessions on this project, and
        # (at session close) distil this session into a new lesson. Disabled for
        # restricted, shareable-key sessions (neither read the owner's lessons nor
        # write a trace). In privacy mode it is off too UNLESS the user opted into
        # read-only recall (memory_recall_in_privacy + ..._coder): past lessons are
        # RECALLED but the close-time write stays blocked (session.py gates it on
        # privacy), so no new trace is created. The store path resolves under the
        # localm home dir, never the project tree.
        self._episode_task: str = ""
        self._episode_store = None
        # WHICH past lessons this run actually recalled ({id, lesson, outcome}),
        # and why recall came back empty when it did, so injected text is
        # traceable and a bad lesson can be forgotten by id. The chat side keeps
        # the same record in ctx.state["memory_used"].
        self._episodes_used: list = []
        self._episodes_degrade_reason: str = ""
        try:
            from localm.config import load_config
            _cfg = load_config()
            _episodic_cfg = bool(_cfg.get("coder_episodic_memory", True))
            _recall_in_privacy = bool(
                _cfg.get("memory_recall_in_privacy")
                and _cfg.get("memory_recall_in_privacy_coder", True))
        except Exception:
            _episodic_cfg = True
            _recall_in_privacy = False
        _private = self.mode == SessionMode.PRIVACY
        _privacy_ok = not _private or _recall_in_privacy
        self._episodic: bool = _episodic_cfg and not self.restricted and _privacy_ok
        if self._episodic:
            try:
                from ..episodes import EpisodeStore
                self._episode_store = EpisodeStore(cwd)
            except Exception:
                self._episode_store = None
                self._episodic = False
        if self._episodic and self._episode_store is not None and not _private:
            self._start_pending_lessons()

    def _init_provenance(self) -> None:
        # Provenance tagging: re-frame results from untrusted (network / MCP)
        # tools as data-not-instructions and harden their boundary, so a fetched
        # page or external server cannot inject instructions into the model loop
        # (indirect prompt injection). Defense in depth - it blocks nothing.
        try:
            from localm.config import load_config
            self._untrusted_provenance: bool = bool(
                load_config().get("coder_untrusted_provenance", True))
        except Exception:
            self._untrusted_provenance = True

    def _warn_and_emit(self, text: str) -> None:
        """Print *text* as a warning and send it to the event sink as ``info``."""
        _agent.print_warning(text)
        self._emit("info", text=text)

    def _init_reviewer(self) -> None:
        # Pre-done self-review: an optional reviewer model reads the diff before the
        # agent declares done and feeds blocking issues back. Off by default; a
        # network reviewer is gated off privacy/restricted (see reviewer_for_agent).
        self._review_task: str = ""
        self._request_text: str = ""
        try:
            from ..reviewer import reviewer_for_agent
            self._reviewer = reviewer_for_agent(
                self.backend, self.mode, self.restricted, warn=self._warn_and_emit,
                payer=self.payer)
        except Exception:
            self._reviewer = None

    def _init_mcp_tools(self, cwd: Path) -> None:
        # MCP: start the project's servers and register their tools BEFORE the
        # system prompt is built so the model learns about them. Failures
        # warn and continue - external servers must never break the agent.
        # A child inherits its parent's servers and bindings rather than
        # spawning a second set. Every mcp_* name in the registry that this
        # agent did not register (another project's server) is disabled for it.
        # The servers come from the session's ToolHooks, read in the same pass
        # its trust digest covers; while they are not trusted none start, and
        # _mcp_deferred holds them for start_deferred_mcp.
        self._mcp_docs: str = ""
        self._mcp_tool_names: frozenset = frozenset()
        self._mcp_deferred = None
        self._mcp_config: Optional[Path] = None
        if self.restricted:
            return
        try:
            if self.parent is not None:
                self._mcp_docs = getattr(self.parent, "_mcp_docs", "") or ""
                mcp_names = list(getattr(self.parent, "_mcp_tool_names", ()))
            else:
                hooks = getattr(self, "_tool_hooks", None)
                mcp_names = []
                if hooks is not None and hooks.has_mcp():
                    self._mcp_config = hooks.config_path
                    if hooks.trusted:
                        mcp_names = self._register_mcp_servers(hooks)
                    else:
                        self._mcp_deferred = hooks
                        self._audit.notice("mcp_untrusted", hooks.untrusted_message())
            self._mcp_tool_names = frozenset(mcp_names)
        except Exception as e:
            _agent.print_warning(f"MCP setup failed: {e}", to_stderr=True)

    def _register_mcp_servers(self, hooks) -> list:
        """Start *hooks*' MCP servers, register their tools and set
        ``_mcp_docs``. Returns the registered tool names; start failures are
        printed as warnings and sent to the event sink as ``info`` events."""
        from ..mcp import register_mcp_tools
        mcp_names, mcp_warnings = register_mcp_tools(
            hooks.project_dir, servers=hooks.mcp_servers,
            on_exit=self._mcp_server_exited)
        for w in mcp_warnings:
            _agent.print_warning(w, to_stderr=True)
            self._emit("info", text=w)
        if mcp_names:
            self._mcp_docs = _foreign_tool_docs(
                "EXTERNAL MCP TOOLS (call exactly like built-in tools)\n",
                mcp_names, _agent.TOOL_REGISTRY)
        return mcp_names

    def _mcp_server_exited(self, message: str) -> None:
        """Say that one of the session's MCP servers exited on its own."""
        _agent.print_warning(message, to_stderr=True)
        self._emit("info", text=message)

    @in_payers_environment
    def start_deferred_mcp(self) -> list:
        """Start the MCP servers held back because they were not trusted, if
        they are trusted now (for this session, or in the trust store, which is
        re-read). Rebuilds the system prompt and the native tool list when tools
        were registered. Returns the registered tool names; empty when nothing
        was held back or it is still untrusted."""
        hooks = getattr(self, "_mcp_deferred", None)
        if hooks is None or self.restricted or not hooks.refresh_trust():
            return []
        self._mcp_deferred = None
        try:
            names = self._register_mcp_servers(hooks)
        except Exception as e:
            _agent.print_warning(f"MCP setup failed: {e}", to_stderr=True)
            return []
        self._mcp_tool_names = frozenset(names)
        self._audit.notice("mcp_started", ", ".join(names) or "(no tools)")
        if self._role_preset is not None:
            self._apply_role_toolset()
        if names:
            self._rebuild_system_prompt()
            backend: Any = self.backend
            if getattr(backend, "native_tools", False):
                backend.set_tools(self._native_tool_defs())
        return names

    def apply_project_trust(self, interactive: bool = False) -> bool:
        """Bring the project's trust-gated files and the project notes in line with
        its current trust, and, in a session that said what the model is given of
        the notes, say a change. Returns whether anything was re-read."""
        applied = self._apply_project_files(interactive)
        applied = self._apply_own_items() or applied
        applied = self._sync_notes() or applied
        self._say_left_out(interactive)
        shown = interactive or self.on_event is not None
        if shown and "_notes_said" in self.__dict__ and (notes := self.notes_news()):
            if self.on_event is None:
                print_info(notes[2])
            self._emit("info", code=notes[0], file=notes[1], text=notes[2])
        return applied

    def _start_run(self) -> None:
        """Begin a run, before anything of it is recorded: drop a stop left from before, ask
        what is still open about links to another computer, and take up the mode the project
        pins. A Stop given while the question is up stands."""
        self._stop_requested = False
        if self.parent is None:
            self._ask_links()
            self._keep_project_mode()

    #: Whether the session's mode was named on the command line, which the project's does not change.
    mode_given: bool = False

    def _keep_project_mode(self) -> None:
        """Lower the session to the mode that the current folder's project pins, when the
        project config is read through a link to another computer and that mode records less,
        unless the mode was named on the command line. What is written already stays."""
        from localm.audit import NullAuditLog, mode_at_least_as_private, project_mode, unregister_coder_session_mode

        from ..data_guard import follow_links
        from ..project_config import ProjectConfigUnreadable, find_project_config
        if self.mode_given:
            return
        try:
            config = find_project_config(self.cwd)
        except ProjectConfigUnreadable:
            return
        # A config behind a link is found only once the user said yes to the link.
        if config is None or follow_links(str(config), str(self.cwd))[1] is None:
            return
        pinned = project_mode(self.cwd)
        if pinned is None or mode_at_least_as_private(self.mode, pinned):
            return
        line = (f"This project pins {pinned.value} mode in .localcoder/config.toml, so this session "
                f"runs in {pinned.value} mode, not {self.mode.value}.")
        unregister_coder_session_mode(self.mode)
        register_coder_session_mode(pinned)
        self.mode = pinned
        cap_backend_session_mode(self.backend, pinned)
        if self._private():
            self._audit.close(end_record=False)
            self._audit = NullAuditLog()
            self._init_episodic_memory(self.cwd)
        self._init_reviewer()
        if page := self.__dict__.get("page"):
            page.mode = pinned.value
        self._warn_and_emit(line)

    def _ask_links(self) -> None:
        """Ask about links of the current folder to another computer that have no answer, where
        somebody can be asked, and after a yes read the project again."""
        if self.parent is not None or self.restricted or self.links_asker is None:
            return
        from ..hook_trust import answer_links, links_question
        question = links_question(self.cwd)
        if question is None:
            return
        with self.counted_question():
            said = self.links_asker(question)
        if said is None:
            return
        if line := answer_links(self.cwd, *said, giver=self._giver()):
            self._warn_and_emit(line)
        if said[0]:
            self._reload_project()

    def _giver(self) -> str:
        """The id of the page session this agent belongs to, "" at a terminal."""
        return getattr(self.__dict__.get("page"), "id", "")

    def _reload_project(self) -> None:
        """Read the current folder's project again: its hooks, demands, languages, instructions,
        notes, skills and, unless the check command was typed or switched off, its check."""
        self._init_tool_hooks(self.cwd)
        self._follow_project()
        hooks = self._tool_hooks
        if hooks is not None and hooks.has_mcp() and self._mcp_config is None:
            # start_deferred_mcp starts them once trusted, report_deferred_mcp says so until then.
            self._mcp_config, self._mcp_deferred = hooks.config_path, hooks
        self._project_trust_loaded = bool(hooks is not None and hooks.trusted)
        if not (self.verify_off or self.typed_verify):
            from localm.debuglog import logger

            from ..verify import detect_verify_command
            try:
                self.verify_cmd = detect_verify_command(self.cwd, self.language_context)
            except Exception as e:                             # noqa: BLE001
                logger.warning("coder: could not detect the check of %s: %s", self.cwd, e)
        self._read_project_files()
        if page := self.__dict__.get("page"):
            page.follow_verify()

    def _ask_include(self, file: str, shares: list[str], include: bool = True) -> frozenset:
        """Of *shares*, which includes of *file* name, those the C and C++ version check may open,
        in lower case: those the user said yes to for such an include, asking about the ones
        without an answer where somebody can be asked. With *include* False, *file* is itself a
        link to the shares, met by a tool. A sub-agent and a restricted session ask
        nobody, and a share that a link of the project leads to is not asked about here."""
        from ..hook_trust import LinksQuestion, answer_include, include_decision, link_shares
        from ..hooks import display_safe
        root = self._root_agent()
        linked = link_shares(root.cwd)
        waiting = [share for share in shares
                   if share.lower() not in linked and include_decision(root.cwd, share) is None]
        if waiting and self.parent is None and self.links_asker is not None and not self.restricted:
            with self.counted_question():
                said = self.links_asker(LinksQuestion(display_safe(file), 0, waiting, include))
            if said is not None and (line := answer_include(root.cwd, waiting, *said, giver=self._giver())):
                self._warn_and_emit(line)
        return frozenset(share.lower() for share in shares if include_decision(root.cwd, share))

    def _say_left_out(self, interactive: bool) -> None:
        """Say, once for each folder of the session, which links to another computer were
        not followed; the line stays in ``links_left_out``."""
        looked = self.__dict__.setdefault("_left_out_looked", set())
        if self.parent is not None or self.cwd in looked:
            return
        looked.add(self.cwd)
        from ..hook_trust import left_out, left_out_line
        if names := left_out(self.cwd):
            line = self.links_left_out = left_out_line(self.cwd, names)
            _agent.print_warning(line, to_stderr=not interactive)
            self._emit("info", text=line, code="links_left_out", names=", ".join(names), count=len(names))

    def _take_project_demands(self) -> None:
        """Let the tools that must always ask in the current folder's project ask, in place
        of those of the folder before: every tool that runs its code when its settings
        cannot be read."""
        from .. import kept_asks
        from ..demands import code_tools, project_demands
        from ..project_config import ProjectConfigUnreadable
        try:
            demands = project_demands(self.cwd)
            names, self.demand_notes, self.kept_asks = demands.always_confirm, demands.notes(), demands.kept
        except ProjectConfigUnreadable as e:
            names, self.demand_notes = code_tools(), [f"Project config could not be read: {e}"]
            self.kept_asks = frozenset()
        self.always_confirm = (self.always_confirm - self._project_confirm) | names
        self._project_confirm = names
        with self._lists_lock:
            self._lists = kept_asks.look(self.cwd)
            self._gone_asks = frozenset()

    def _look_at_list(self, begin: bool = False) -> None:
        """Keep in force what went missing from an ``always_confirm`` of this folder or one
        above it since the last look, and forget what stands in it again. The project's part
        of ``always_confirm`` grows with what is in force now; with *begin* it becomes that,
        and the lists are taken as they are. Safe to call from any thread."""
        from .. import kept_asks
        from ..demands import project_demands, with_code_tools
        from ..project_config import ProjectConfigUnreadable
        with self._lists_lock:
            before, now = self._lists, kept_asks.look(self.cwd, self._lists)
            if not begin and now == before:
                return
            private = self._writes_nothing()
            gone = {} if begin else kept_asks.lost(self.cwd, before, now)
            off: list[str] = []
            for key, names in gone.items():
                said = {n for each, _ in self._names_said_off.values() for n in each.get(key, ())}
                off += [n for n in names if n in said]
                if left := [n for n in names if n not in said]:
                    kept_asks.keep(key[0], left, private, key[1])
            for folder, names in kept_asks.by_folder(self.cwd).items():
                back = [n for n in names if n in ((now[folder].names or ()) if folder in now else ())]
                try:
                    if back:
                        kept_asks.release(folder, back, private)
                except (OSError, kept_asks.TrustStoreUnreadable) as e:
                    self._warn_and_emit(f"which tools still ask in this project could not be changed: {e}")
            # A file that cannot be read now is compared with what it held before.
            self._lists = {**now, **{f: before[f]._replace(stamp=()) for f, s in now.items()
                                     if s.names is None and f in before and before[f].names is not None}}
            try:
                demands = project_demands(self.cwd)
            except ProjectConfigUnreadable:
                return
            names = demands.always_confirm if begin else demands.always_confirm | (
                self._project_confirm - frozenset(with_code_tools(off)))
            self.always_confirm = (self.always_confirm - self._project_confirm) | names
            self._project_confirm = names
            self._gone_asks = frozenset() if begin else (
                self._gone_asks | (demands.kept - self.kept_asks)) & demands.kept
            self.kept_asks = demands.kept

    def list_matches(self, pattern: str) -> bool:
        """Whether a ``search_replace`` for *pattern* finds something in a settings file that
        is watched (:meth:`_look_at_list`)."""
        from ..project_config import _CONFIG_NAME
        from ..tools.files import pattern_in_files
        with self._lists_lock:
            files = [folder / _CONFIG_NAME for folder in self._lists]
        return pattern_in_files(pattern, files)

    def names_taken_off(self, texts: dict) -> tuple[dict, frozenset]:
        """What a change that gives files the new *texts* (by resolved path) takes off the
        ``always_confirm`` in force: the names by what they would be kept for
        (``kept_asks.lost``), and the tools that no longer ask each time then. Both empty
        when it takes none off, or when settings cannot be read then."""
        from .. import kept_asks
        from ..demands import with_code_tools
        nothing: tuple[dict, frozenset] = {}, frozenset()
        with self._lists_lock:
            now = kept_asks.look(self.cwd, self._lists)
            then = kept_asks.with_texts(self.cwd, now, texts)
            if any(s.names is None for s in then.values()):
                return nothing
            gone = {key: names for key, names in kept_asks.lost(self.cwd, now, then).items()
                    if then.get(key[0]) is not now.get(key[0])}
            still = {*kept_asks.in_force(self.cwd, then), *(self.always_confirm - self._project_confirm)}
            tools = (frozenset(with_code_tools([n for names in gone.values() for n in names]))
                     & self.always_confirm) - frozenset(with_code_tools(still))
        return (gone, tools) if tools else nothing

    def _look_after(self, call: Any, ok: bool) -> None:
        """:meth:`_look_at_list` of the top agent after *call*. What somebody said yes to
        for this call no longer asks here either; without *ok* that yes does not count."""
        root = self._root_agent()
        with root._lists_lock:
            if not ok:
                root._names_said_off.pop(id(call), None)
            root._look_at_list()
            off = root._names_said_off.pop(id(call), ({}, frozenset()))[1] - root.always_confirm
        agent: Any = self
        while off and agent is not root:
            agent.always_confirm -= off
            agent = agent.parent

    def _writes_nothing(self) -> bool:
        """Whether this session writes nothing to the disk on its own."""
        from localm.audit import automatic_write_allowed
        return self._private() or not automatic_write_allowed("coder", cwd=self.cwd)

    def settle_kept_asks(self, put_back: bool, names=None) -> None:
        """End what is kept in force (``kept_asks``), of it only *names* when given: with
        *put_back* they are written into the project's settings again, else they no longer
        ask. Raises OSError, ValueError, kept_asks.TrustStoreUnreadable or
        ProjectConfigUnreadable, which leaves everything as it was."""
        from .. import kept_asks
        from ..demands import code_tools, project_demands
        with self._lists_lock:
            project_demands(self.cwd)
            self._look_at_list()
            ended = self.kept_asks if names is None else self.kept_asks & frozenset(names)
            stored = {*ended, *([EXECUTES_PROJECT_CODE] if code_tools() & self.kept_asks <= ended else [])}
            if put_back:
                kept_asks.put_back(self.cwd, stored)
            else:
                for folder, here in kept_asks.by_folder(self.cwd).items():
                    if any(n in stored for n in here):
                        kept_asks.release(folder, stored)
                self.always_confirm -= ended & self._project_confirm
                self._project_confirm -= ended
            self._lists = {**self._lists, **{f: s for f, s in kept_asks.look(self.cwd, self._lists).items() if put_back}}
            self.kept_asks = project_demands(self.cwd).kept

    def _follow_project(self) -> None:
        """Take up what the project of the new current folder demands, and its languages."""
        self._take_project_demands()
        for note in self.demand_notes:
            self._emit("info", text=note)
        if not self.restricted:
            self._take_project_languages(getattr(self, "_tool_hooks", None))

    def _apply_own_items(self) -> bool:
        """Take up a change in which own items of the project wait (ToolHooks.describe_own):
        resolve its ``[toolchains]`` again, beside the programs the user chose, and read the
        project notes again. Returns whether it changed."""
        hooks = getattr(self, "_tool_hooks", None)
        if hooks is None or self.restricted or self.parent is not None:
            return False
        hooks.refresh_trust()
        waiting = hooks.describe_own(True)
        if waiting == self._own_waiting:
            return False
        self._own_waiting = waiting
        self._take_project_languages(hooks)
        self._load_notes()
        self._rebuild_system_prompt()
        self._restart_record()
        return True

    def _take_project_languages(self, hooks) -> None:
        """Resolve the languages and the allowed ``[toolchains]`` of the current folder's
        project again, beside the programs the user chose. *hooks* is its ToolHooks or
        None."""
        from dataclasses import replace

        from ..hook_trust import TOOLCHAINS, own_allowed
        from ..project_config import ProjectConfigUnreadable, load_project_config
        from ..toolchains import ToolchainError, resolve_context, settings_from_config
        old = self.language_context
        typed = {k: tool for k, tool in old.user_toolchains.items()
                 if tool.origin == "set by the user"}
        plain = replace(old.settings, toolchains=(), config_languages=(), config_toolchains=())
        try:
            langs, chains = settings_from_config(load_project_config(self.cwd))
            plain = replace(plain, config_languages=langs)
            ctx = resolve_context(
                self.cwd, replace(plain, config_toolchains=tuple(
                    c for c in chains if c[:2] not in typed)),
                trusted=hooks is not None and hooks.allowed(TOOLCHAINS)
                and own_allowed(self.cwd, TOOLCHAINS))
        except (ProjectConfigUnreadable, ToolchainError, ValueError) as e:
            _agent.print_warning(f"Language settings: {e}", to_stderr=True)
            ctx = resolve_context(self.cwd, plain)
        ctx.settings = replace(ctx.settings, toolchains=old.settings.toolchains)
        ctx.user_toolchains.update(typed)
        self._language_context = ctx

    def _apply_project_files(self, interactive: bool) -> bool:
        """Bring the project's trust-gated files in line with its current trust
        (hook_trust.py): when that changed since they were last read, re-read
        the project memory, ``.localcoder/system.md`` (unless ``--system``
        overrides it) and the skills, and rebuild the system prompt and the
        native tool list. While the project stays untrusted and declares no hook
        or MCP server, say so once per session. Returns whether anything was
        re-read. Nothing for a restricted session or a sub-agent."""
        hooks = getattr(self, "_tool_hooks", None)
        if hooks is None or self.restricted or self.parent is not None:
            return False
        if not hooks.has_project_items():
            return False
        trusted = hooks.refresh_trust()
        if not trusted and not hooks.has_commands() and hooks.claim_untrusted_report():
            msg = hooks.untrusted_message()
            _agent.print_warning(msg, to_stderr=not interactive)
            self._emit("info", text=msg)
            self._audit.notice("project_untrusted", msg)
        if trusted == getattr(self, "_project_trust_loaded", False):
            return False
        self._project_trust_loaded = trusted
        self._read_project_files()
        return True

    def _read_project_files(self) -> None:
        """Read the project's trust-gated files and rebuild the system prompt and the native
        tool list."""
        self._load_notes()
        if self._system_override is None:
            self._custom_instructions = _agent.load_custom_instructions(self.cwd)
        self._init_skill_tools(self.cwd)
        if self._role_preset is not None:
            self._apply_role_toolset()
        if self._inherited_skill_tools is not None:
            self._apply_inherited_skill_toolset()
        self._rebuild_system_prompt()
        record = self.__dict__.get("_provider_rec")
        if record is not None:
            record.invalidate()
        backend: Any = self.backend
        if getattr(backend, "native_tools", False):
            backend.set_tools(self._native_tool_defs())

    def report_deferred_mcp(self, interactive: bool) -> None:
        """Say, once per session, that the project's MCP servers were not
        started because they are not trusted. Nothing when none were held back
        or the session already reported its untrusted project commands."""
        hooks = getattr(self, "_mcp_deferred", None)
        if hooks is None or not hooks.claim_untrusted_report():
            return
        msg = hooks.untrusted_message()
        _agent.print_warning(msg, to_stderr=not interactive)
        self._emit("info", text=msg)

    def _init_tool_hooks(self, cwd: Path) -> None:
        """Load the project's tool hooks and MCP servers (hooks.py) into
        ``self._tool_hooks``.

        None for a restricted session, and when the project config declares no
        hooks and no MCP server. A child shares its parent's hooks object, so
        the parent's trust decision covers it. A project config that cannot be
        parsed but mentions hooks loads ToolHooks.unreadable, which refuses
        every tool call; one that does not mention them loads none. Either is
        reported. When MCP servers are held back for the config this loads
        (a reload after /cd within the same project), the newly loaded object
        replaces the held-back one, so trusting it starts them."""
        try:
            self._load_tool_hooks(cwd)
        finally:
            deferred = getattr(self, "_mcp_deferred", None)
            hooks = self._tool_hooks
            self._own_waiting: list = hooks.describe_own(True) if hooks is not None else []
            if deferred is not None and hooks is not None:
                from ..hook_trust import config_key
                if config_key(hooks.config_path) == config_key(deferred.config_path):
                    self._mcp_deferred = hooks

    def _load_tool_hooks(self, cwd: Path) -> None:
        self._tool_hooks = None
        if self.restricted:
            return
        if self.parent is not None:
            self._tool_hooks = getattr(self.parent, "_tool_hooks", None)
            return
        from ..hooks import ToolHooks
        from ..project_config import ProjectConfigUnreadable
        try:
            self._tool_hooks = ToolHooks.load(cwd)
        except ProjectConfigUnreadable as e:
            import re
            mentions = True
            if e.path is not None:
                try:
                    mentions = re.search(rb"(?m)^\s*(\[\[?\s*hooks\b|hooks\s*[.=])",
                                         Path(e.path).read_bytes()) is not None
                except OSError:
                    mentions = True
            if mentions and e.path is not None:
                self._tool_hooks = ToolHooks.unreadable(Path(e.path), str(e))
            else:
                _agent.print_warning(
                    f"Tool hooks and MCP servers not loaded: project config unreadable ({e})",
                    to_stderr=True)
                return
        if self._tool_hooks is not None:
            for w in self._tool_hooks.warnings:
                _agent.print_warning(w, to_stderr=True)
                self._audit.notice("tool_hook_config", w)

    def _init_plugin_tools(self) -> None:
        print_warning = _agent.print_warning
        TOOL_REGISTRY = _agent.TOOL_REGISTRY
        # External plugin tools: register any tools exported by installed
        # plugins, the same way as MCP and before the prompt is built. External
        # code defaults to "destructive" (needs confirmation). Failures warn.
        self._plugin_docs: str = ""
        if self.restricted:
            return
        try:
            from ..plugin_tools import register_plugin_tools
            plugin_names, plugin_warnings = register_plugin_tools()
            for w in plugin_warnings:
                print_warning(w, to_stderr=True)
            if plugin_names:
                self._plugin_docs = _foreign_tool_docs(
                    "EXTERNAL PLUGIN TOOLS (call exactly like built-in tools)\n",
                    plugin_names, TOOL_REGISTRY)
        except Exception as e:
            print_warning(f"Plugin tool setup failed: {e}", to_stderr=True)

    def _init_skill_tools(self, cwd: Path) -> None:
        print_warning = _agent.print_warning
        # Agent skills: discover SKILL.md folders and expose list_skills/use_skill,
        # the same way as MCP/plugins and before the prompt is built. Read-only
        # tools; a skill's prescribed actions still go through the usual confirm.
        self._skill_docs: str = ""
        if self.restricted:
            return
        try:
            from ..skills import register_skill_tools
            skill_names, skill_warnings = register_skill_tools(cwd)
            for w in skill_warnings:
                print_warning(w, to_stderr=True)
            if skill_names:
                self._skill_docs = (
                    "AGENT SKILLS: call list_skills to see available skills, then "
                    "use_skill(name) to load one's instructions and follow it."
                )
        except Exception as e:
            print_warning(f"Skill setup failed: {e}", to_stderr=True)

    def _notify_scope_does_not_confine_shell(self) -> None:
        """Once per session: say plainly that an active scope does not confine the
        shell tools, when any of them is actually enabled.

        ``--scope`` reads as "this session can only touch these files", and for
        every file tool it is exactly that. run_shell / run_tests execute a
        process, which no path-arg check can confine, so they are left out
        (_INTENTIONALLY_UNSCOPED) and this notice states so at runtime."""
        print_warning = _agent.print_warning
        if not self.scope:
            return
        if self.parent is not None:
            return    # a sub-agent is not a separate session: the parent already said it
        from .constants import _SHELL_UNSCOPED_TOOLS
        enabled = sorted(_SHELL_UNSCOPED_TOOLS - set(self.disabled_tools))
        if not enabled:
            return    # e.g. a restricted session: no shell at all, so nothing to warn about
        msg = (
            f"scope '{self.scope}' confines the file tools only. "
            f"{'/'.join(enabled)} execute a process, which a path check cannot "
            "confine, so a command can still read and write outside the scope. "
            "Disable them for a hard boundary."
        )
        print_warning(msg)
        self._emit("info", text=msg)
        self._audit.notice("scope_shell_unconfined", msg)

    def _apply_browser_toolset(self) -> None:
        """Disable every browser tool unless this session may browse.

        Subtractive like the narrowings below it, so it composes with them in
        any order. When the capability IS granted this removes nothing, and a
        restricted or role-narrowed session still drops the tools through its
        own allowlist."""
        if self.browser_enabled:
            return
        from ..agent.constants import _BROWSER_TOOLS
        TOOL_REGISTRY = _agent.TOOL_REGISTRY
        self.disabled_tools = self.disabled_tools | (
            frozenset(_BROWSER_TOOLS) & frozenset(TOOL_REGISTRY))

    def _apply_restricted_toolset(self) -> None:
        TOOL_REGISTRY = _agent.TOOL_REGISTRY
        # A shareable, non-owner session gets NO external (MCP/plugin/skill) tools
        # and ONLY the SAFE_RESTRICTED_TOOLS allowlist. Drop the external docs and
        # disable every tool not in the allowlist (run_shell, run_tests, git_commit/
        # push, fetch_url, generate_image, read_env, spawn_agent, any external tool)
        # so the model is neither offered nor able to execute them. Default-deny: a
        # newly-added tool is disabled here too.
        self._mcp_docs = self._plugin_docs = self._skill_docs = ""
        self.disabled_tools = self.disabled_tools | (
            frozenset(TOOL_REGISTRY) - SAFE_RESTRICTED_TOOLS)

    def _apply_role_toolset(self) -> None:
        """Narrow this session to its role's allowlist. STRICTLY SUBTRACTIVE.

        The new disabled set is a UNION with what is already disabled, never an
        assignment, so a role can only ever REMOVE capability: it cannot hand back
        a tool the parent disabled, nor one a restricted (shareable, non-owner)
        session forbids. That ordering matters - this runs after
        _apply_restricted_toolset, so restricted-then-role composes to the
        intersection of both allowlists rather than whichever ran last.

        Subtracting from the LIVE registry (like the restricted path above, and
        for the same reason) means every dynamically registered MCP / plugin /
        skill tool is denied to a role by default: an allowlist cannot be
        outflanked by a tool that did not exist when the preset was written.
        """
        TOOL_REGISTRY = _agent.TOOL_REGISTRY
        assert self._role_preset is not None  # guarded at the call site
        # External tool docs go too: a narrowed child that cannot call any of
        # them does not read their documentation either.
        self._mcp_docs = self._plugin_docs = self._skill_docs = ""
        self.disabled_tools = self.disabled_tools | (
            frozenset(TOOL_REGISTRY) - self._role_preset.allowed_tools)

    # ------------------------------------------------------------------ #
    #  Active-skill restriction: SKILL.md allowed-tools, hard-enforced     #
    # ------------------------------------------------------------------ #

    def _apply_inherited_skill_toolset(self) -> None:
        """Carry a spawning parent's active skill restriction into this child.

        Without it, ``allowed-tools: read_file, spawn_agent`` is a one-line
        bypass of the whole gate: the skill delegates, and the child - a fresh
        Agent with no active skill - writes files the skill never declared.
        STRICTLY SUBTRACTIVE, a union with what is already disabled, applied
        after every dynamic tool has registered.

        The skill's own two tools stay reachable so a child can still read the
        skill's bundled files (see SKILL_META_TOOLS).
        """
        from ..skills import SKILL_META_TOOLS
        TOOL_REGISTRY = _agent.TOOL_REGISTRY
        assert self._inherited_skill_tools is not None   # guarded at the call site
        self.disabled_tools = self.disabled_tools | (
            frozenset(TOOL_REGISTRY)
            - self._inherited_skill_tools - SKILL_META_TOOLS)

    def active_skill_tools(self) -> Optional[frozenset]:
        """The live allowed-tools intersection, or None when nothing is active.

        Public because the spawn path (tools/agents.py) has to read it off the
        parent to hand it to a child. Expires the same way every other read does,
        so a stale restriction from an earlier turn is never inherited.
        """
        with self._skill_lock:
            self._expire_active_skill_locked()
            return self._active_skill_tools

    def _record_typed_request(self, text: str) -> None:
        """Remember *text* as typed by the user (the input fit never cuts a
        message that holds it). Keeps the last 64."""
        if text:
            typed = self.__dict__.setdefault("_typed_requests", [])
            typed.append(text)
            del typed[:-64]

    @property
    def _last_user_request(self) -> str:
        """The raw text of the most recent USER request (not a mid-run nudge).

        A property, rather than a plain attribute, so the SETTER can count user
        requests - that count is what retires an active skill's restriction (see
        _activate_skill). loop.py assigns this at exactly the three user entry
        points (run_task / continue_task / chat) and nowhere else, so observing
        the assignment gives the turn boundary exactly, with no cooperation
        needed from loop.py and no hook inside the agentic loop to keep in step.

        Observing the ASSIGNMENT and not the VALUE is the point: a user who
        repeats a request verbatim still starts a new turn, and comparing the
        strings would silently miss it.
        """
        return self.__dict__.get("_last_user_request_text", "")

    @_last_user_request.setter
    def _last_user_request(self, value: str) -> None:
        self.__dict__["_last_user_request_text"] = value
        # getattr default: a subclass or a restored checkpoint could conceivably
        # assign this before __init__ has run its state block.
        self._user_request_seq = getattr(self, "_user_request_seq", 0) + 1

    def _activate_skill(self, name: str, allowed_tools) -> None:
        """Arm ``name``'s allowed-tools restriction for the rest of this turn.

        THE RESTRICTION ONLY EVER NARROWS. It is intersected with any skill
        already active, and the dispatch gate is checked on top of (never
        instead of) ``disabled_tools``, so the tools that can actually run are
        ``(registry - disabled_tools) & every active skill's allowed-tools``.
        The same strictly-subtractive invariant roles.py states for role presets.

        THERE IS NO RELEASE THE MODEL CAN CALL, and a second use_skill intersects
        rather than replaces. A SKILL.md body is UNTRUSTED content (skills.py),
        so any widening the model can reach is a one-line bypass - "release the
        restriction, then write_file", or "load this other skill that declares
        nothing, then write_file". The only boundary the model cannot reach is
        the human's next request: hence the sequence check below.

        An absent or empty allowed-tools arms NOTHING - the field is optional in
        the format and most skills omit it. An unrestricted skill contributes no
        set to intersect, so loading one while a restricted skill is active
        leaves the restriction exactly as it was.
        """
        allowed = frozenset(t for t in (allowed_tools or ()) if t)
        if not allowed:
            return
        with self._skill_lock:
            self._expire_active_skill_locked()
            self._active_skill_seq = self._user_request_seq
            self._active_skill_tools = (
                allowed if self._active_skill_tools is None
                else self._active_skill_tools & allowed)
            if name not in self._active_skill_names:
                self._active_skill_names.append(name)

    def _expire_active_skill_locked(self) -> None:
        """Drop the restriction if it belongs to an earlier user request.

        Lazy rather than cleared at a turn boundary: the boundary lives in
        loop.py's ``_loop``, and expiring on READ needs nothing there at all.
        Caller must hold ``_skill_lock``.
        """
        if self._active_skill_seq != self._user_request_seq:
            self._active_skill_tools = None
            self._active_skill_names = []
            self._active_skill_seq = self._user_request_seq

    def _skill_gate_denial(self, tool_name: str) -> Optional[str]:
        """The refusal message when an active skill forbids ``tool_name``, else None.

        The enforcement half of ``allowed-tools``, kept beside the state it
        reads; the dispatcher owns only the branch that acts on the answer.
        """
        from ..skills import SKILL_META_TOOLS
        with self._skill_lock:
            self._expire_active_skill_locked()
            allowed = self._active_skill_tools
            names = ", ".join(self._active_skill_names)
        if (allowed is None or tool_name in allowed or tool_name in SKILL_META_TOOLS
                or tool_name in INTERACTION_TOOLS
                or tool_name == "search_tools"):
            return None
        return (
            f"'{tool_name}' was not run: the active skill ({names}) declares "
            f"allowed-tools: {', '.join(sorted(allowed))}, and nothing outside "
            "that list may run while it is loaded. Do the task with the tools "
            "the skill declares, or tell the user this skill cannot do what "
            f"they asked without {tool_name}."
        )

    @property
    def turns(self) -> int:
        return self._turns

    @property
    def last_run_ok(self) -> bool:
        """False if the LAST run failed (max_turns, a circuit breaker, a stop)
        rather than completing normally.

        Per-run, not per-session: a fresh run re-arms it, so a later healthy turn
        in the same session reports ok. ``_had_any_failure`` is the session-wide
        answer."""
        return self._last_run_ok

    @property
    def denied_unconfirmed(self) -> list[tuple[str, str]]:
        """Tool calls the LAST run denied for want of a confirmation, as
        ``(tool name, reason)`` in call order, minus any call that later ran
        with identical arguments. ``reason`` is ``"lenient"`` when only the
        call's loose format required confirmation, ``"localm-data"`` or
        ``"localm-restricted"`` for a call reaching localm's own data,
        ``"kept-job"``, ``"untrusted-content"``, else ``"unconfirmable"``.
        Per-run, like ``last_run_ok``."""
        return [(name, reason) for name, _key, reason in self._denied_unconfirmed]

    @property
    def last_verify_state(self) -> Optional[str]:
        """How the exit-code oracle ended for the LAST run.

        ``"passed"`` (exited 0), ``"failed"`` (still failing after the retries),
        ``"inconclusive"`` (the command could not run, or collected nothing), or
        None when no check ran at all. Per-run, like ``last_run_ok``."""
        return self._last_verify_state

    @property
    def total_tokens(self) -> int:
        """Cumulative token count across all LLM calls in this session (server estimate)."""
        return self._total_tokens

    def get_todos(self) -> list[dict]:
        """The model's current task list, as a copy (see :attr:`_todos`)."""
        with self._todos_lock:
            return [dict(t) for t in self._todos]

    def set_todos(self, todos: list[dict]) -> None:
        """Replace the task list. Copies in, so the caller cannot mutate the
        stored list afterwards; the whole-list swap under the lock is what makes
        two set_todos calls in one parallel batch last-writer-wins instead of
        torn."""
        with self._todos_lock:
            self._todos = [dict(t) for t in todos]

    def _say_progress(self, text: str, *, work: bool = False) -> None:
        """Report one progress line to ``progress_sink``, or to stderr when
        none is set; with *work*, a line about a tool call that is written or
        run, to ``work_sink`` when that is set. A raising sink is logged and
        ignored."""
        sink = work and self.work_sink or self.progress_sink
        if sink is None:
            from ..display import print_progress
            print_progress(text)
            return
        try:
            sink(text)
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("progress sink raised: %s", e)

    def child_progress_sink(self, child_name: str, *,
                            work: bool = False) -> Optional[Callable[[str], None]]:
        """Where a foreground child agent named *child_name* reports its
        progress, each line prefixed with its name: this agent's event sink as
        a ``status`` event, this agent's own progress channel when it reports
        progress or runs interactively, else None. With *work* the sink is for
        the child's ``work_sink``, and its events carry a ``phase``."""
        if self.on_event is not None and work:
            return lambda text: self._emit("status", text=f"{child_name}: {text}",
                                           code=None, phase=f"{child_name}: {text}")
        if self.on_event is not None:
            return lambda text: self._emit("status", text=f"{child_name}: {text}",
                                           code=None)
        if self.report_progress or self._interactive:
            return lambda text: self._say_progress(f"{child_name}: {text}", work=work)
        return None

    def _emit(self, event_type: str, **data) -> None:
        """Send a structured event to the registered sink. Never raises."""
        if self.on_event is None:
            return
        if event_type in ("tool_call", "tool_result") and "call_id" not in data:
            from .execution import current_call_id
            call_id = current_call_id()
            if call_id is not None:
                data["call_id"] = call_id
        try:
            self.on_event({"type": event_type, **written_out(data)})
        except Exception as e:
            # A broken sink must not kill the agent loop, but dropping the event
            # in total silence hides the breakage: a consumer wired before it is
            # ready loses every event with nothing to find later. Log, continue.
            from localm.debuglog import logger
            logger.debug("on_event sink raised on a %r event: %s", event_type, e)

    def _record_error(self, tool: str, output: str) -> None:
        """Append a tool/command failure to the bounded session error trace that
        feeds the close-time episode reflection. Each entry is collapsed to one
        trimmed line; the newest _MAX_ERROR_TRACE are kept."""
        from .constants import _MAX_ERROR_TRACE
        line = " ".join((output or "").split())[:200]
        if not line:
            return
        self._error_trace.append(f"{tool}: {line}")
        if len(self._error_trace) > _MAX_ERROR_TRACE:
            self._error_trace = self._error_trace[-_MAX_ERROR_TRACE:]

    @property
    def disabled_tools(self) -> frozenset:
        """Tools this session may never run: the explicit set, plus every
        ``mcp_*`` tool in the live registry that this agent did not register
        itself (another project's server), plus, for a restricted session, every
        live registry tool outside ``SAFE_RESTRICTED_TOOLS`` (so a plugin or
        skill tool another session registers later is denied too). Read fresh
        on every access."""
        disabled = self._disabled_tools | self._foreign_mcp_names()
        if getattr(self, "restricted", False):
            disabled |= frozenset(_agent.TOOL_REGISTRY) - SAFE_RESTRICTED_TOOLS
        return disabled

    @disabled_tools.setter
    def disabled_tools(self, value) -> None:
        self._disabled_tools = frozenset(value or ())

    @property
    def _native_tools_effective(self) -> bool:
        """True when the backend sends tool schemas natively with each request
        (``native_tools`` is True and the connected server supports it)."""
        return (getattr(self.backend, "native_tools", False) is True
                and getattr(self.backend, "supports_native_tools", True) is not False)

    def _activate_tools(self, names) -> None:
        """Mark *names* as activated by search_tools. Never rebuilds the system
        prompt. Thread-safe."""
        with self._activated_lock:
            self._activated_tools = self._activated_tools | frozenset(names)

    def _native_tool_defs(self) -> list:
        """The OpenAI-format tool definitions this session declares: every
        enabled tool except deferred ones search_tools has not activated. For a
        small-family model nothing is deferred and search_tools is left out,
        matching its system prompt."""
        from ..prompts import deferred_tool_names, detect_model_family
        family_id = getattr(self, "_family_id", "") or self._model_name
        disabled = self.hidden_tools
        hidden = deferred_tool_names(disabled, family_id) - self._activated_tools
        if family_id and detect_model_family(family_id) == "small":
            hidden = hidden | {"search_tools"}
        return [d for d in _build_openai_tool_defs()
                if d.get("function", {}).get("name") not in disabled | hidden]

    def _foreign_mcp_names(self) -> frozenset:
        mine = getattr(self, "_mcp_tool_names", frozenset())
        return frozenset(n for n in _agent.TOOL_REGISTRY
                         if n.startswith("mcp_") and n not in mine)

    def request_stop(self) -> None:
        """Ask the loop to stop at the next safe point (turn or token boundary)."""
        self._stop_requested = True

    detached = False

    _stream_unseen = False

    @property
    def stream_unseen(self) -> bool:
        """True when a reply nobody sees is still streamed, so a stop or a
        cancel ends it between two tokens. A sub-agent of such an agent answers
        True too."""
        agent = self
        while agent is not None:
            if agent._stream_unseen:
                return True
            agent = getattr(agent, "parent", None)
        return False

    @stream_unseen.setter
    def stream_unseen(self, value: bool) -> None:
        self._stream_unseen = bool(value)

    # Class defaults, used by an Agent built without __init__.
    _asks_open = 0
    _asks_lock = threading.Lock()

    @property
    def stop_pending(self) -> bool:
        """True once this run should stop: a stop was requested on this agent
        or on an ancestor that is blocked on this run, or it was cancelled.
        A detached (background) agent follows only its own stop and cancel;
        the ancestor walk ends at it."""
        if self._stop_requested or self.cancelled:
            return True
        agent = self
        while agent is not None and not agent.detached:
            agent = getattr(agent, "parent", None)
            if agent is not None and getattr(agent, "_stop_requested", False):
                return True
        return False

    @property
    def cancelled(self) -> bool:
        """True once this agent, or any ancestor, has been cancelled."""
        agent = self
        while agent is not None:
            if agent._cancel_event.is_set():
                return True
            agent = getattr(agent, "parent", None)
        return False

    @property
    def cancel_reason(self) -> str:
        """Why this agent tree was cancelled; empty while it is not."""
        agent = self
        while agent is not None:
            if agent._cancel_event.is_set():
                return agent._cancel_reason
            agent = getattr(agent, "parent", None)
        return ""

    def cancel(self, reason: str = "cancelled") -> None:
        """Cancel this run and every child of it: no further tool call runs
        and the loop stops at its next check. Cancelling a ROOT agent also
        aborts the generation in flight on a backend that can abort one (the
        backend is shared by the whole tree) and stops the session's running
        background shell jobs the user did not keep (``jobctl.release``); a
        child's cancel leaves both to the root.
        Irreversible for this agent tree."""
        self._cancel_reason = reason or "cancelled"
        self._cancel_event.set()
        self._stop_requested = True
        if self.parent is not None:
            return
        abort = getattr(self.backend, "cancel", None)
        if callable(abort):
            try:
                abort(self._cancel_reason)
            except Exception as e:                        # noqa: BLE001
                from localm.debuglog import logger
                logger.debug("cancel: backend abort raised: %s", e)
        try:
            from ..jobctl import host_of, local_jobs, log_stopped
            why = f"its run was cancelled: {self._cancel_reason}"
            log_stopped(local_jobs.release(self.job_owner), why)
            host = host_of(self)
            holds = getattr(host, "holds", None)
            if host is not local_jobs and (not callable(holds) or holds(self.job_owner)):
                log_stopped(host.release(self.job_owner), why)
        except Exception:                                 # noqa: BLE001
            from localm.debuglog import logger
            logger.warning("cancel: the run's background shell jobs could not be "
                           "stopped", exc_info=True)

    def queue_message(self, text: str, typed: Optional[str] = None) -> None:
        """
        Queue a steering message for delivery at the next turn boundary.

        Thread-safe - the GUI calls this from the request thread while the
        agent loop runs in its own thread. The message is injected into the
        conversation before the next LLM call, so the user can redirect a
        running task ("also add logging", "skip the tests") without stopping
        it. Messages queued after a task finishes are delivered at the start
        of the next one. *typed* is what the person typed of *text*, all when None.
        """
        with self._queue_lock:
            self._queued_messages.append((text, text if typed is None else typed))

    def queued_count(self) -> int:
        with self._queue_lock:
            return len(self._queued_messages)

    def _drain_queued(self) -> list[tuple[str, str]]:
        with self._queue_lock:
            msgs, self._queued_messages = self._queued_messages, []
        return msgs
