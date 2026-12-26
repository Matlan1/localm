# SPDX-License-Identifier: AGPL-3.0-or-later
"""``dispatch_parallel``: run up to two child agents at once, each in its own git
worktree, and return their diffs for EXPLICIT human review.

RELATION TO ``spawn_agent``
---------------------------
``spawn_agent`` hands the child the parent's own ``cwd``. Two of those running at
once would edit the same files in the same directory with no isolation at all, so
``spawn_agent`` is marked destructive and runs strictly serially. This tool gives
each child its own checkout, so two children can edit the SAME file without
interfering, and the parent's working tree is never touched. Concurrency is
available only through the isolation, never without it.

WHAT IS AND IS NOT ISOLATED (do not overstate this)
---------------------------------------------------
Isolated: every file tool. They all resolve paths through ``_confine(cwd, path)``
(tools/base.py:84), which rejects anything outside ``cwd``. With ``cwd`` set to the
child's own worktree, file reads and writes genuinely cannot escape it.

NOT isolated: ``run_shell`` and ``run_tests``. Both are in
``_INTENTIONALLY_UNSCOPED`` (agent/constants.py:36-38) because a path-argument check
cannot confine arbitrary code. A child can still shell its way out of its worktree.
So worktree isolation is REAL for file tools and BEST-EFFORT for shell. Describe it
that way; do not call a dispatched child sandboxed.

NEVER AUTO-MERGE
----------------
Each child's work is committed to its own branch and the diff is returned. Nothing
is ever merged; the human decides what to keep.

The BRANCH is the durable artifact; the WORKTREE is transient. After a child
finishes its work is committed, the diff captured, and the worktree removed, so
the review artifact survives with nothing left lying around on disk. Committing
is not merging: the parent's tree is untouched either way.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FuturesTimeout
from pathlib import Path
from typing import Any, Optional

from ..providers import in_payers_environment
from .. import child_limit
from .. import delegated as _delegated
from ..confirm import invoke_confirm
from ..run_end import FINISHED, TESTS_FAIL, end_of
from .base import INCOMPLETE, ToolResult, _truncate, because
from .git import (
    WORKTREE_PREFIX,
    WORKTREE_SUBDIR,
    _git,
    git_commit_all_in,
    git_list_child_worktrees,
    git_prune_child_worktrees,
    git_repo_root,
    git_worktree_add,
    git_worktree_remove,
)

# The cap: the practical resident-model ceiling on one consumer GPU. This is not
# a scheduler.
MAX_PARALLEL_TASKS = 2

# Wall-clock budget for the whole batch when the caller gives none: None, no
# limit. The children end at their turn limit, or when the parent run stops.
DEFAULT_CHILD_TIMEOUT_S: Optional[float] = None

# Seconds between two checks, while a child waits for the confirmation channel,
# that the run has not been stopped.
_CONFIRM_STOP_POLL_S = 0.25

# Guards the creation of each root agent's confirmation-channel lock.
_CHANNEL_LOCKS_GUARD = threading.Lock()


# Seconds between two checks for Ctrl+C while dispatch_parallel waits for a child.
_WAIT_SLICE_S = 0.5


# Statuses of a child the parent stopped waiting for while it ran; its
# worktree is left in place.
_ABANDONED = ("timeout", "interrupted")


def _abandon_interrupted(futures: dict) -> None:
    """Parent thread, when its wait for *futures* (future -> outcome) was left
    by an exception (Ctrl+C): every child still running is stopped and sealed
    ``interrupted``; its worktree is left in place."""
    for fut, outcome in futures.items():
        if outcome.sealed:
            continue
        if fut.cancel():
            outcome.seal("not_started", "never started: the dispatch was interrupted.")
            continue
        if fut.done():
            continue
        outcome.stop("interrupted by Ctrl+C")
        outcome.seal("interrupted", (
            "interrupted while it ran; it was told to stop and its worktree, still "
            "held by the running thread, was left in place rather than removed."))


def _wait_in_slices(fut, deadline: Optional[float]) -> None:
    """Wait for *fut* until the ``time.monotonic()`` *deadline* (None: no
    limit) in ``_WAIT_SLICE_S`` slices, so Ctrl+C (which Windows delivers only
    between such waits) raises KeyboardInterrupt at once. Raises
    ``concurrent.futures.TimeoutError`` at the deadline, and whatever *fut*
    raised."""
    while True:
        left = None if deadline is None else deadline - time.monotonic()
        if left is not None and left <= 0:
            fut.result(timeout=0)
            return
        try:
            fut.result(timeout=_WAIT_SLICE_S if left is None else min(left, _WAIT_SLICE_S))
            return
        except _FuturesTimeout:
            continue


def _confirm_channel_lock(parent: Any) -> threading.RLock:
    """The lock a child of *parent*'s run holds while it prompts at the
    terminal: one per root agent (the agent at the top of *parent*'s ``parent``
    chain). Children of one run prompt one at a time; separate runs each have
    their own lock."""
    root = parent
    while getattr(root, "parent", None) is not None:
        root = root.parent
    with _CHANNEL_LOCKS_GUARD:
        lock = getattr(root, "_confirm_channel_lock", None)
        if lock is None:
            lock = threading.RLock()
            root._confirm_channel_lock = lock
    return lock


def _asks_on_terminal(parent: Any) -> bool:
    """Whether *parent*'s run asks its questions at a terminal: the root agent
    of its ``parent`` chain has no confirm handler."""
    root = parent
    while getattr(root, "parent", None) is not None:
        root = root.parent
    return getattr(root, "confirm_handler", None) is None


def _run_stopped(parent: Any) -> bool:
    """Whether *parent*'s run was stopped or cancelled."""
    return bool(getattr(parent, "stop_pending", False))


def _serialised_confirm_handler(parent: Any, child_label: str):
    """The confirmation channel for one concurrent child.

    Wraps the parent's real channel so that (a) on a terminal (the run's root
    agent has no confirm handler) only one child of the run can prompt at a
    time, the others waiting for it until the run is stopped, while through a
    confirm handler (a GUI, which shows several questions at once) each child
    asks at once, and (b) the human is told WHICH child is asking before the
    prompt - on the terminal by the announcement line below, and in the GUI by
    the ``agent`` keyword this relays to the parent's handler (../confirm.py).

    Fail-closed: when the parent has no channel at all (a genuinely unattended
    run), this returns None, and the caller's ``needs_confirm`` branch denies the
    tool rather than self-approving. It never invents an approval; it only queues
    and labels real ones.
    """
    from .agents import _inherited_confirm_handler
    base = _inherited_confirm_handler(parent)
    if base is None:
        # Unattended: no channel to serialise. Returning None keeps the child on
        # execution.py's fail-CLOSED branch. Do NOT substitute a permissive default.
        return None
    terminal = _asks_on_terminal(parent)

    def handler(call, agent: Optional[str] = None) -> bool:
        # *agent* is the optional attribution keyword (see ../confirm.py). The
        # child's Agent supplies its own name there, so this relays it; the
        # child_label fallback covers a caller that invokes the wrapper directly.
        agent = agent or child_label
        if not terminal:
            _announce_asker(agent, call)
            return invoke_confirm(base, call, agent=agent)
        lock = _confirm_channel_lock(parent)
        while not lock.acquire(timeout=_CONFIRM_STOP_POLL_S):
            if _run_stopped(parent):
                try:
                    from ..display import console, safe_markup
                    console.print(
                        f"    [yellow]sub-agent '{safe_markup(child_label)}': the run "
                        f"was stopped - not asking about "
                        f"{safe_markup(getattr(call, 'name', 'tool'))}[/yellow]"
                    )
                except Exception:
                    pass
                return False
        try:
            _announce_asker(agent, call)
            return invoke_confirm(base, call, agent=agent)
        finally:
            lock.release()

    return handler


def _announce_asker(child_label: str, call) -> None:
    """Name the child that is about to prompt.

    With several children alive, an unattributed "run_shell? [y/N]" is ambiguous.
    The prompt itself is rendered by the parent's own handler (terminal or GUI)
    and the ToolCall is not rewritten to carry a label, so this prints an
    attribution line immediately before the prompt instead.

    This line is the TERMINAL half of the attribution and is what a REPL user
    sees, including where a child borrows the parent's ``_confirm_tool`` (a plain
    one-argument handler that cannot be told a label). The GUI half travels the
    confirm chain as the optional ``agent`` keyword (../confirm.py) and reaches
    the browser on the confirm_request event, so a GUI user sees WHICH child is
    asking on the approval card itself.
    """
    try:
        from ..display import console, safe_markup, visible
        console.print(
            f"    [cyan]sub-agent '{safe_markup(visible(child_label))}' is asking to run "
            f"{safe_markup(getattr(call, 'name', 'a tool'))}[/cyan]"
        )
    except Exception:
        # Attribution is a display aid; never let it break a confirmation flow.
        pass


def _normalise_tasks(tasks: Any) -> tuple[list[dict], Optional[str]]:
    """Accept the shapes a model actually emits and return [{name, task, model}].

    Tolerates a list of strings, a list of dicts, or a single string, because a
    local model will produce all three. Returns (tasks, error).
    """
    if tasks is None:
        return [], "dispatch_parallel needs a 'tasks' list"
    if isinstance(tasks, (str, bytes)):
        tasks = [tasks]
    if isinstance(tasks, dict):
        tasks = [tasks]
    if not isinstance(tasks, (list, tuple)):
        return [], f"'tasks' must be a list, got {type(tasks).__name__}"

    out: list[dict] = []
    for i, entry in enumerate(tasks):
        if isinstance(entry, str):
            out.append({"name": f"child{i + 1}", "task": entry, "model": None})
        elif isinstance(entry, dict):
            text = entry.get("task") or entry.get("prompt") or entry.get("description")
            if not text:
                return [], f"task {i + 1} has no 'task' text"
            raw_name = str(entry.get("name") or f"child{i + 1}")
            model = entry.get("model")
            if model is not None and not isinstance(model, str):
                # Rejected HERE, at the edge: an unhashable value (a dict or a
                # list, both shapes a local model emits) would otherwise raise
                # TypeError out of the set comprehension that builds the
                # requested-model set, past every cleanup path.
                return [], (f"task {i + 1}'s 'model' must be a model name (a "
                            f"string), got {type(model).__name__}")
            out.append({
                "name": _safe_label(raw_name) or f"child{i + 1}",
                "task": str(text),
                "model": model,
            })
        else:
            return [], f"task {i + 1} must be a string or an object, got {type(entry).__name__}"
    return out, None


def _absorb_child_errors(parent: Any, errors: list) -> None:
    """Fold a finished child's error trace into the parent, and nothing else.

    ERRORS ONLY. A child ran in its own worktree, so its
    ``_changed_files`` keys are relative to a tree this parent does not have:
    merging them would make ``session_diff()`` resolve them against the PARENT's
    cwd and either fabricate a diff for a file the parent never touched or lose
    the child's work silently. Errors carry no path, so that half stays valid -
    the same split the background absorption path makes.

    Called on the parent's OWN thread once every worker has been waited on, never
    from a worker.
    """
    if not errors:
        return
    from ..agent.constants import _MAX_ERROR_TRACE
    trace = getattr(parent, "_error_trace", None)
    if trace is None:
        return
    trace.extend(errors)
    if len(trace) > _MAX_ERROR_TRACE:
        parent._error_trace = trace[-_MAX_ERROR_TRACE:]


def _safe_label(raw: str) -> str:
    """A filesystem- and git-safe slug for a branch/worktree name."""
    keep = [c if (c.isalnum() or c in "-_") else "-" for c in raw.strip().lower()]
    slug = "".join(keep).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug[:32]


class _ChildOutcome:
    """What happened to one dispatched child, for the review report.

    SHARED BETWEEN TWO THREADS, so the writes are synchronised. A child that
    outlives the batch deadline is ABANDONED, not stopped - a Python thread
    cannot be killed - so its worker is still running, and still holds a
    reference to this object, while the parent reports on it and tears the batch
    down. Two rules make that safe:

    * The PARENT's terminal verdict is authoritative and one-way. ``seal()``
      records it and locks the object; no later worker write can move the status
      off it.
    * A WORKER publishes through ``publish()`` only, which writes every field
      under one lock acquisition. The fields are read together, so a parent never
      sees ``status="ok"`` next to the ``turns=0`` of a child that had not
      finished.

    A refused publish is a real event and is REPORTED (``late_note``), never
    silently dropped: the child did finish, just too late to be used, and the
    files it wrote are sitting uncommitted in a worktree that is left in place.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        # ok | tests fail | error | timeout | interrupted | not_started | rejected. "timeout"
        # means the child was RUNNING when the batch deadline expired and was
        # abandoned; "interrupted" means it was running when Ctrl+C ended the
        # parent's wait, and was stopped and abandoned; "not_started" means it
        # never ran at all (see the wait loop).
        self.status = "pending"
        self.detail = ""
        self.errors: list = []   # the child's own _error_trace, folded into the
                                 # parent on the parent's thread after the wait
        self.denied: list = []   # the child's _denied_unconfirmed, folded the same way
        self.branch = ""
        self.worktree = ""       # the worktree root (what we create and remove)
        self.child_cwd = None    # where the child actually runs inside it
        self.diff = ""
        self.turns = 0
        self.cleanup_warning = ""
        self.model = ""          # the model this child ACTUALLY ran on
        self.file_count = 0      # files this child changed, for the /diff footer
        # What an abandoned worker tried to report after the parent had already
        # given up on it. Rendered in the report; see the class docstring.
        self.late_note = ""
        self._lock = threading.Lock()
        self._sealed = False
        self._sealed_at = 0.0
        self._agent: Any = None
        self._stop_reason: Optional[str] = None

    @property
    def sealed(self) -> bool:
        """Whether the parent has given its verdict (:meth:`seal`)."""
        with self._lock:
            return self._sealed

    def attach(self, agent: Any) -> None:
        """Worker thread: *agent* is this child's agent. Cancelled at once when
        :meth:`stop` came first."""
        with self._lock:
            self._agent = agent
            reason = self._stop_reason
        if reason is not None:
            agent.cancel(reason)

    def stop(self, reason: str) -> None:
        """Parent thread: cancel this child's agent (now, or when it is
        attached): no further tool call of it runs and it ends at its next
        check."""
        with self._lock:
            self._stop_reason = reason
            agent = self._agent
        if agent is not None:
            agent.cancel(reason)

    def seal(self, status: str, detail: str) -> None:
        """Record the PARENT's terminal verdict and lock out later worker writes.

        Parent thread only. After this the status is final: a worker that finishes
        afterwards can no longer change what was reported.
        """
        with self._lock:
            self._sealed = True
            self._sealed_at = time.monotonic()
            self.status = status
            self.detail = detail

    def publish(self, **fields) -> bool:
        """Publish a WORKER's fields atomically. Worker thread only.

        Returns False - having written NOTHING - when the parent has already
        sealed a verdict for this child, and records the refusal for the report.
        """
        with self._lock:
            if self._sealed:
                self.late_note = self._describe_late_locked(fields)
                return False
            for key, value in fields.items():
                setattr(self, key, value)
            return True

    def _describe_late_locked(self, fields: dict) -> str:
        """Word a refused publish. Caller holds the lock."""
        late = time.monotonic() - self._sealed_at
        verdict = fields.get("status") or "a result"
        return (
            f"this child kept running and finished {late:.1f}s AFTER the batch was "
            f"given up on, reporting '{verdict}'. That result arrived too late to "
            f"be used, so the '{self.status}' above stands. Anything it wrote is "
            "uncommitted in its worktree; re-run the task if you need the result."
        )


def _child_backend(backend: Any, model: Any) -> tuple:
    """The backend a child asked to run on *model* uses, and a detail line
    (empty when nothing needs saying): ``agents.child_backend`` decides, and a
    parent that cannot offer the model keeps its own backend."""
    from .agents import child_backend
    child, detail, _refused = child_backend(backend, model)
    return child, detail


@in_payers_environment
def _run_one_child(parent: Any, spec: dict, child_cwd: Path, branch: str,
                   max_turns: int, outcome: _ChildOutcome) -> None:
    """Run one child agent to completion inside its own worktree.

    *child_cwd* is where the child runs, which mirrors the parent's position within
    the repo and so may be a subdirectory of the worktree root rather than the root
    itself. ``outcome.worktree`` remains the root, which is what gets committed,
    diffed, and removed.

    Runs on a pool worker, so every write to *outcome* goes through
    ``publish()`` - never a bare attribute assignment. This thread can outlive the
    parent's wait (an abandoned child cannot be killed, only left), and a bare
    assignment from here would overwrite the parent's own verdict. ``detail`` is
    accumulated in a LOCAL string rather than read back off the shared object, so
    there is no read-modify-write across the two threads either.
    """
    from ..agent import Agent
    from .agents import (
        _isolated_verify_cmd,
        inherit_session_state,
        inherited_child_kwargs,
        model_fallback_detail,
        model_not_registered,
    )

    backend, detail = _child_backend(parent.backend, spec.get("model"))

    # Published before the run so an abandoned child still reports which model it
    # was on. The deadline cannot realistically have passed this early, and if it
    # somehow has, publish() refuses rather than writing over the verdict.
    outcome.publish(model=getattr(backend, "model_id", "") or "", detail=detail)

    # One shared constructor for every child agent, so this path and spawn_agent
    # cannot drift apart on a safety property. scope is INHERITED, not set to the
    # worktree: cwd is what confines the file tools here (each resolves through
    # _confine), so re-scoping would add nothing and would DISCARD a narrowing the
    # parent had. An inherited glob like "src/**" stays meaningful because the
    # child sits at the same relative position inside its worktree as the parent
    # occupies in the repo.
    #
    # verify_cmd is always computed here, never left None: every child this
    # function builds is worktree-isolated, so its diff lands in a tree the
    # parent's own pre-done verify_cmd (if any) never sees, and without an oracle
    # of its own a child would be reported ok on a diff nothing checked. See
    # _isolated_verify_cmd.
    def _build(on: Any) -> Any:
        built: Any = Agent(**inherited_child_kwargs(
            parent,
            backend=on,
            cwd=child_cwd,
            name=spec["name"],
            max_turns=max_turns,
            # The serialising wrapper, so concurrent children cannot talk over each
            # other on the parent's single confirmation channel.
            confirm_handler=_serialised_confirm_handler(parent, spec["name"]),
            verify_cmd=_isolated_verify_cmd(parent, child_cwd),
        ))
        inherit_session_state(parent, built)
        # Make the child's location introspectable: a caller that reports on a
        # finished child needs to know which worktree and branch its diff belongs to.
        built.worktree_path = outcome.worktree or str(child_cwd)
        built.worktree_branch = branch
        return built

    child = _build(backend)
    outcome.attach(child)
    try:
        result_text = child.run_task(spec["task"])
    except Exception as exc:
        if backend is parent.backend or not model_not_registered(exc):
            raise
        child.close()
        detail = model_fallback_detail(spec.get("model"), exc)
        backend = parent.backend
        outcome.publish(model=getattr(backend, "model_id", "") or "", detail=detail)
        child = _build(backend)
        outcome.attach(child)
        result_text = child.run_task(spec["task"])
    if result_text:
        from localm.textguard import compose, untrusted_span
        detail = compose(detail + "\n" if detail else "",
                         untrusted_span(str(result_text)))
    # ASK THE CHILD whether it succeeded. run_task RETURNS its failure message
    # rather than raising (a child that hit max_turns or tripped the circuit
    # breaker comes back normally), so reaching here without an exception is not
    # success. The status feeds the report, the ToolResult, the /diff delegated
    # footer, the parent's own last_run_ok, the --ci exit code and the episodic
    # outcome.
    #
    # ONE publish for the whole verdict, so the parent can never read a status
    # next to the turns/errors/detail of a child that had not finished yet. It is
    # refused outright if the parent already gave up on this child - see
    # _ChildOutcome. The child's error trace is kept even though its CHANGED
    # FILES are not: errors carry no path, so they stay valid in the parent,
    # while file keys would resolve against the parent's cwd and fabricate or
    # lose a diff. Same split the background path makes. Stashed here, folded in
    # on the parent's own thread once the wait is over, so a worker never mutates
    # parent state.
    outcome.publish(
        turns=getattr(child, "turns", 0),
        status={FINISHED: "ok", TESTS_FAIL: TESTS_FAIL}.get(end_of(child), "error"),
        errors=list(getattr(child, "_error_trace", None) or []),
        denied=list(getattr(child, "_denied_unconfirmed", None) or []),
        detail=detail,
    )


def tool_dispatch_parallel(
    cwd: Path,
    tasks: Any = None,
    max_turns: int = 10,
    timeout_s: Optional[float] = DEFAULT_CHILD_TIMEOUT_S,
    _parent_agent: Optional[Any] = None,
) -> ToolResult:
    """
    Run up to 2 sub-tasks CONCURRENTLY, each in its own git worktree.

    Each child gets an isolated checkout on its own branch, so two children may edit
    the same file without interfering and your working tree is never modified. Each
    child's work is committed to its branch and its diff returned FOR REVIEW.
    Nothing is merged - you decide what to keep.

    Parameters
    ----------
    tasks:
        1 or 2 sub-tasks. Either plain strings, or objects with ``task`` (required),
        ``name``, and ``model``.
    max_turns:
        Per-child iteration cap (default 10).
    timeout_s:
        Wall-clock budget in seconds for the WHOLE batch, not per child: one
        shared deadline for every child together. A child still running when it
        expires is abandoned and reported; a child that never got a slot is
        reported as never started. None or 0 (the default): no limit, the batch
        waits for every child, each bounded by max_turns and by a stop of the
        parent run.

    Notes
    -----
    This tool is registered ``destructive=True``, with two consequences: under
    ``--dry-run`` the whole dispatch is skipped (no worktrees, no child turns
    burned), and an unattended parent with ``auto_approve=False`` and no confirm
    handler FAILS CLOSED on it instead of dispatching unconfirmed.
    """
    if _parent_agent is None:
        return ToolResult.error("dispatch_parallel requires a running parent agent")
    from .agents import patch_mode_refusal
    from .agents import unapproved_programs
    refusal = patch_mode_refusal(_parent_agent, "dispatch_parallel")
    if refusal is not None:
        return refusal

    from .agents import child_turns_refusal
    refusal = child_turns_refusal(max_turns, "dispatch_parallel")
    if refusal is not None:
        return refusal

    if timeout_s is not None:
        try:
            timeout_s = float(timeout_s)
        except (TypeError, ValueError):
            return ToolResult.error(
                f"timeout_s must be a number of seconds, or 0 for no limit; got {timeout_s!r}")
        if timeout_s < 0:
            return ToolResult.error(
                f"timeout_s must be 0 (no limit) or more; got {timeout_s:g}")
        timeout_s = timeout_s or None

    specs, err = _normalise_tasks(tasks)
    if err:
        return ToolResult.error(err)
    if not specs:
        return ToolResult.error("dispatch_parallel needs at least one task")
    if len(specs) > MAX_PARALLEL_TASKS:
        return ToolResult.error(
            f"dispatch_parallel takes at most {MAX_PARALLEL_TASKS} tasks, got "
            f"{len(specs)}. The cap matches the practical limit of about two "
            "resident models on one GPU; it is a deliberate design constraint, not "
            "a quota to retry around. Run the remaining work in a second dispatch."
        )

    repo = git_repo_root(cwd)
    if repo is None:
        return ToolResult.error(
            f"dispatch_parallel needs a git repository (worktree isolation is how "
            f"the children are kept apart), but '{cwd}' is not inside one."
        )

    # Who was already holding the budget BEFORE we take any of it. Captured up
    # front because once we acquire, describe_holders() would also list OUR OWN
    # children and report them to the user as if they were the blockers.
    prior_holders = child_limit.describe_holders()

    # EVERYTHING that can hold a slot happens inside the try below, so the finally
    # is the single place the budget is returned. An exception raised between an
    # acquire and the `try` would skip the release entirely, and child_limit's
    # gate is a process-wide singleton with no timeout and no reaper.
    tokens: list[Any] = []
    # Every future we submitted, readable from the finally: the budget release
    # needs to know which children are still alive, and an early return must not
    # leave the name undefined.
    futures_started: list[Any] = []
    degraded = ""
    residency_note = ""
    outcomes = [_ChildOutcome(s["name"]) for s in specs]
    created: list[tuple[Path, str, _ChildOutcome]] = []
    run_id = uuid.uuid4().hex[:8]
    # Where the parent sits inside the repo, so each child can be placed at the
    # SAME relative spot in its worktree rather than at the (wider) worktree root.
    try:
        _rel = cwd.resolve().relative_to(repo.resolve())
        rel_cwd = None if str(_rel) == "." else _rel
    except ValueError:
        rel_cwd = None

    try:
        # Take the concurrency budget before creating anything on disk, but INSIDE
        # the guarded block so every exit path returns it.
        for spec in specs:
            tok = child_limit.try_acquire("parallel", spec["name"])
            if tok is None:
                break
            tokens.append(tok)

        if not tokens:
            return ToolResult.error(
                "no child-agent slots are free: " + prior_holders +
                f". The limit is {child_limit.MAX_CONCURRENT_CHILDREN} concurrent "
                "children in total across all dispatch mechanisms."
            )

        if len(tokens) < len(specs):
            degraded = (
                f"NOTE: only {len(tokens)} of {len(specs)} child slots were free "
                f"({prior_holders}), so the tasks ran with reduced "
                "parallelism rather than being rejected. Results are unaffected.\n\n"
            )

        # Two DISTINCT models only run genuinely side by side when the server can
        # hold both resident: it loads alongside with no eviction when free VRAM is
        # measured and fits, and otherwise evicts the idle LRU peer (http_server.py).
        # Requesting two models that do not both fit therefore means the two children
        # take turns evicting each other rather than running in parallel.
        #
        # That is NOT predicted here and the caller's explicit model choice is
        # never rewritten: the server stays the authority. The SAFE case is the
        # default (omit `model` and both children share the parent's
        # already-resident engine), and when two distinct models ARE asked for the
        # condition is stated and each child reports which model it ran on.
        requested = {s.get("model") for s in specs if s.get("model")}
        if len(requested) > 1:
            residency_note = (
                "NOTE: two different models were requested. They run truly "
                "concurrently only if the server can hold both resident; if VRAM "
                "does not allow it, it will evict one to load the other and the "
                "children take turns instead of running in parallel. Each child's "
                "actual model is reported below. Omit 'model' to run both on the "
                "already-resident one.\n\n"
            )

        base_sha, ok = _git(repo, "rev-parse", "HEAD")
        if not ok:
            # An empty repo has no commit to branch a worktree from. Say that
            # plainly instead of letting `worktree add` fail with git's wording.
            return ToolResult.error(
                f"'{repo}' has no commits yet, so there is nothing to base an "
                "isolated worktree on. Make an initial commit first."
            )
        base_sha = base_sha.splitlines()[0].strip()

        # 1. Create one worktree per child.
        for spec, outcome in zip(specs, outcomes, strict=True):
            label = _safe_label(spec["name"]) or "child"
            wt_name = f"{WORKTREE_PREFIX}{label}-{run_id}"
            worktree = repo / WORKTREE_SUBDIR / wt_name
            branch = f"coder/{label}-{run_id}"
            out, ok = git_worktree_add(repo, worktree, branch, base_sha)
            if not ok:
                # Sealed like every other parent verdict. No worker exists for
                # this child (it is dropped from `runnable` below and never
                # submitted), so there is nothing to lock out; sealing uniformly
                # keeps "the parent's verdict is final" true of the whole class.
                outcome.seal("error",
                             f"could not create an isolated worktree: {out}")
                continue
            outcome.branch = branch
            outcome.worktree = str(worktree)
            # The child's cwd mirrors the parent's position WITHIN the repo. If the
            # parent is working in repo/sub, handing the child the worktree ROOT
            # would widen its reach to files the parent itself could not touch
            # (cwd is what confines the file tools), so re-apply the same subpath.
            outcome.child_cwd = worktree / rel_cwd if rel_cwd else worktree
            created.append((worktree, branch, outcome))

        runnable = [(s, o) for s, o in zip(specs, outcomes, strict=True) if o.status == "pending"]
        if not runnable:
            return ToolResult.error(
                "dispatch_parallel could not create any isolated worktree:\n" +
                "\n".join(f"  {o.name}: {o.detail}" for o in outcomes)
            )

        # 2. Run them. max_workers is the number of slots we actually hold, so the
        #    global child budget is respected even when it forces sequential runs.
        pool = ThreadPoolExecutor(max_workers=max(1, len(tokens)))
        futures = {}
        try:
            for spec, outcome in runnable:
                wt = outcome.child_cwd or Path(outcome.worktree)
                fut = pool.submit(_run_one_child, _parent_agent, spec, wt,
                                  outcome.branch, max_turns, outcome)
                futures[fut] = outcome
                futures_started.append(fut)
            # ONE shared deadline for the whole batch, not a fresh timeout per
            # future: waiting `timeout_s` on each in turn would let two hung
            # children block the parent for twice the budget the caller asked for.
            deadline = None if timeout_s is None else time.monotonic() + timeout_s
            try:
                for fut, outcome in futures.items():
                    try:
                        _wait_in_slices(fut, deadline)
                    except _FuturesTimeout:
                        # cancel() SUCCEEDS only on a future that never started. With
                        # fewer slots than tasks the pool runs them in turn, so an
                        # earlier child can burn the whole batch deadline while a later
                        # one is still QUEUED. That one is not a timeout: it never ran,
                        # it holds no worktree and it burned no turns, so it is
                        # reported as never started and torn down normally.
                        if fut.cancel():
                            outcome.seal("not_started", (
                                f"never started: the batch's {timeout_s:g}s budget was "
                                "already spent by the other child(ren) before a slot "
                                "freed up. It ran no turns and changed nothing. Re-run "
                                "it on its own, or raise timeout_s."
                            ))
                        else:
                            # Running, and a thread cannot be killed, only abandoned.
                            # It writes into its OWN worktree, so an abandoned child
                            # corrupts only its own checkout.
                            #
                            # SEALED, not assigned: cancel() returning False is
                            # positive proof that worker is still alive and still
                            # holding this object, so a bare assignment here is a write
                            # it can overwrite a moment later.
                            outcome.seal("timeout", (
                                f"exceeded the {timeout_s:g}s batch budget and was "
                                "abandoned. Its worktree is still held by the running "
                                "thread, so it was left in place rather than "
                                "force-removed."
                            ))
                    except Exception as exc:
                        # The future raised, so its worker has stopped - but seal for
                        # the same reason: the parent's verdict is the one reported.
                        outcome.seal("error", f"{type(exc).__name__}: {exc}")
            except BaseException:
                _abandon_interrupted(futures)
                raise
        finally:
            pool.shutdown(wait=False)

        # Fold each child's error trace into the parent, on the PARENT's thread
        # now that every worker has been waited on or abandoned. Errors only,
        # never the child's changed-file keys: those are relative to a tree this
        # parent does not have.
        for outcome in outcomes:
            if outcome.errors:
                _absorb_child_errors(_parent_agent, outcome.errors)
            child_denied = getattr(outcome, "denied", None)
            if child_denied:
                _parent_agent._absorb_denials(child_denied, outcome.name)

        # 3. Commit each child's work and capture its diff BEFORE teardown. A child
        #    that never started has nothing to commit and no diff to read; running
        #    the commit anyway would only manufacture a "could not commit" warning.
        for worktree, _branch, outcome in created:
            if outcome.status in ("timeout", "interrupted", "not_started"):
                continue
            refusal = unapproved_programs(_parent_agent, worktree)
            if refusal:
                outcome.cleanup_warning = refusal
                continue
            msg = f"coder child '{outcome.name}' ({run_id})"
            out, ok = git_commit_all_in(worktree, msg)
            if not ok:
                outcome.cleanup_warning = f"could not commit child work: {out}"
                continue
            diff, dok = _git(worktree, "diff", base_sha, "HEAD", "--stat", "-p",
                             timeout=30)
            if dok:
                outcome.diff, _ = _truncate(diff)
                names, nok = _git(worktree, "diff", "--name-only", base_sha, "HEAD",
                                  timeout=30)
                outcome.file_count = (
                    len([ln for ln in names.splitlines() if ln.strip()])
                    if nok and names != "(no output)" else 0
                )
            else:
                outcome.cleanup_warning = f"could not read the child's diff: {diff}"

        # Record each change-set on the parent so /diff and /changes can POINT at
        # it. A pointer, never merged into the parent's own diff: session_diff()
        # feeds the self-reviewer and episodic memory, so foreign content there
        # would corrupt two model-facing loops.
        for _wt, branch, outcome in created:
            if not branch or outcome.status == "not_started":
                # Nothing ran, so there is no change set to point at: the branch is
                # still exactly base_sha and its worktree has been removed.
                continue
            _delegated.record(_parent_agent, _delegated.DelegatedChangeSet(
                label=outcome.name,
                branch=branch,
                file_count=outcome.file_count,
                source="parallel",
                status=outcome.status,
                base=base_sha,
                diff=outcome.diff,
            ))

    finally:
        # 4. Tear down every worktree we created, on success AND on failure, and
        #    release the concurrency budget no matter what happened.
        for worktree, branch, outcome in created:
            if outcome.status in _ABANDONED:
                # A live thread still holds it; removing would fail "busy" anyway.
                outcome.cleanup_warning = (
                    f"worktree left in place at {worktree} (a live process still "
                    f"holds it); branch '{branch}' keeps any committed work"
                )
                continue
            refusal = unapproved_programs(_parent_agent, worktree)
            if refusal:
                outcome.cleanup_warning = refusal
                continue
            out, ok = git_worktree_remove(repo, worktree)
            if not ok:
                # A failed removal is REAL (dirty tree, or a process still holding
                # it). Report it so the operator can reap it; never --force past it.
                outcome.cleanup_warning = out
                continue
            if outcome.status == "not_started" and branch:
                # Nothing ever ran on it, so the branch is still exactly base_sha
                # and there is no work to preserve. Leaving it would litter the
                # user's branch list with an empty branch per never-started child.
                # -d (never -D): if it somehow does carry a commit, git refuses and
                # we keep it rather than destroy work.
                _git(repo, "branch", "-d", branch)

        # SCOPED prune, with its outcome REPORTED. A bare `git worktree prune` is
        # repo-wide and takes no pathspec, so it would also drop the record of a
        # USER's worktree that merely lives on a drive that is not mounted right
        # now. Runs only when something was actually created: a dispatch rejected
        # for lack of a free slot has nothing of ours to reap.
        if created:
            pruned, pok = git_prune_child_worktrees(repo)
            if not pok and outcomes:
                # APPEND to whatever is there: picking "the first outcome with no
                # warning yet" finds nothing when every child already has one, and
                # the prune failure would then disappear.
                target = outcomes[0]
                target.cleanup_warning = (
                    f"{target.cleanup_warning}; {pruned}"
                    if target.cleanup_warning else pruned)

        # Return the budget only for children that have actually TERMINATED. An
        # abandoned child is still running and still occupying the box, so its slot
        # goes back when its thread really ends, not when this call returns.
        # Releasing unconditionally would let two abandoned-but-live children plus
        # two newly admitted ones run at once, so the rule is the one the
        # background path also states: released on FINISH, not on submit.
        # add_done_callback fires immediately if the future finished in the
        # meantime, so there is no lost-release race.
        #
        # Pair each token with the child it was TAKEN FOR wherever the two line
        # up: child_limit's holder list is what a later rejection NAMES, so
        # keeping child1's token alive to cover child2's thread would report a
        # child that finished long ago as the one still running. Where they
        # cannot line up - fewer slots than tasks, so child2 is occupying the slot
        # child1 finished with - a spare token is held back instead. The budget
        # counts RUNNING children, so the COUNT is what must never be wrong; the
        # label is the diagnostic.
        keep: list = []
        spare: list = []
        unpaired: list = []
        for i in range(max(len(tokens), len(futures_started))):
            tok = tokens[i] if i < len(tokens) else None
            fut = futures_started[i] if i < len(futures_started) else None
            live = fut is not None and not fut.done()
            if tok is not None and live:
                keep.append((fut, tok))
            elif tok is not None:
                spare.append(tok)
            elif live:
                unpaired.append(fut)
        for fut in unpaired:
            if not spare:
                break
            keep.append((fut, spare.pop(0)))
        for tok in spare:
            child_limit.release(tok)
        for fut, tok in keep:
            fut.add_done_callback(
                lambda _f, _tok=tok: child_limit.release(_tok))

    from localm.textguard import compose
    ended = sum(o.status in ("ok", TESTS_FAIL) for o in outcomes)
    red = sum(o.status == TESTS_FAIL for o in outcomes)
    return ToolResult(
        ok=ended > 0,
        output=compose(degraded, residency_note, _render_report(outcomes, repo)),
        summary=_render_summary(outcomes),
        outcome=INCOMPLETE if 0 < ended < len(outcomes) else "",
        why=because("agents_tests_fail", n=ended, of=len(outcomes), red=red) if red
        else because("agents_finished", n=ended, of=len(outcomes)),
    )


def _render_summary(outcomes: list[_ChildOutcome]) -> str:
    done = sum(1 for o in outcomes if o.status == "ok")
    red = sum(1 for o in outcomes if o.status == TESTS_FAIL)
    return (f"dispatch_parallel: {done}/{len(outcomes)} child(ren) finished"
            + (f", {red} with failing tests; " if red else "; ") +
            "diffs returned for review, nothing merged")


def _stripped(value):
    """``value.strip()`` that keeps any untrusted ranges over what survives."""
    from localm.textguard import slice_guarded
    text = str(value)
    lead = len(text) - len(text.lstrip())
    return slice_guarded(value, lead, len(text.rstrip()))


def _render_report(outcomes: list[_ChildOutcome], repo: Path):
    from localm.textguard import compose, compose_join, untrusted_span
    lines: list = [
        "Parallel dispatch finished. NOTHING HAS BEEN MERGED - each child's work is "
        "committed on its own branch for you to review and merge (or delete).",
        "",
    ]
    for o in outcomes:
        lines.append(f"=== {o.name} [{o.status}] ===")
        if o.branch:
            lines.append(f"branch:   {o.branch}")
        if o.worktree:
            lines.append(f"worktree: {o.worktree}")
        if o.model:
            lines.append(f"model:    {o.model}")
        if o.turns:
            lines.append(f"turns:    {o.turns}")
        if o.detail:
            lines.append(_stripped(o.detail))
        if o.cleanup_warning:
            lines.append(f"WARNING: {o.cleanup_warning}")
        denied = getattr(o, "denied", None)
        if denied:
            from ..runner import describe_denied
            lines.append("DENIED: " + describe_denied(
                [(name, reason) for name, _key, reason in denied]))
        # A worker that finished after the parent gave up. Its result was refused
        # (the sealed verdict above is what stands), but refusing it silently would
        # hide both that the work exists and where it is.
        if o.late_note:
            lines.append(f"NOTE: {o.late_note}")
        if o.diff:
            lines.append("")
            lines.append(_stripped(compose(untrusted_span(o.diff))))
        elif o.status == "ok":
            lines.append("(no file changes)")
        lines.append("")

    # Surface anything of ours still on disk. After a clean run this is empty; a
    # non-empty list means an earlier dispatch was hard-killed between creating a
    # worktree and removing it.
    live = [p for p in git_list_child_worktrees(repo)
            if str(p) not in {o.worktree for o in outcomes if o.status in _ABANDONED}]
    if live:
        lines.append("Worktrees from this or an earlier dispatch are still on disk "
                     "(a hard kill can orphan one):")
        for p in live:
            lines.append(f"    {p}")
        lines.append("    Remove a finished one with: git worktree remove <path>")
        lines.append("")

    merged = [o.branch for o in outcomes if o.branch and o.status == "ok"]
    if merged:
        lines.append("To take one of these, review the diff then merge its branch, "
                     "e.g.:")
        lines.append(f"    git -C {repo} merge --no-ff {merged[0]}")
    return compose_join("\n", lines)
