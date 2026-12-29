# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``spawn_agent`` tool: launch a focused child Agent for a sub-task.

The ``Agent`` class is imported lazily inside the call so a test that
monkeypatches ``localm.plugins.coder.agent.Agent`` is honoured, and so the
tools package has no import-time dependency on the agent module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..run_end import FINISHED, STOPPED, TESTS_FAIL, end_in, end_of, verdict
from localm.debuglog import logger

from .base import INCOMPLETE, ToolResult, because
from .files import tool_read_file

# Sentinel: "no explicit scope given, inherit the parent's". A plain None cannot
# serve, because None is itself a meaningful scope value (no confinement).
_INHERIT = object()


def _inherited_confirm_handler(parent: Any):
    """The channel the CHILD asks for approval on: the parent's REAL one.

    A child always runs ``run_task`` -> ``_loop(interactive=False)``, so it can
    never use execution.py's own interactive prompt branch. Inheriting only the
    parent's ``confirm_handler`` therefore leaves the default interactive REPL
    (``localm coder`` without ``--yes``: auto_approve=False AND
    confirm_handler=None, because the terminal REPL confirms via ``_confirm_tool``
    rather than a handler) with no channel at all, so every delegated
    write/shell/git hits the fail-closed branch and is DENIED even though the
    user is sitting at the terminal the parent's own tools prompt on. Inheriting
    the parent's confirmation posture means ASK, not block.

    Precedence:
    - the parent's own handler when it has one (GUI/web routes to the browser);
    - else the parent's terminal prompt when the parent is genuinely in an
      interactive loop. spawn_agent runs synchronously inside the parent's own
      tool call, so that terminal is free and the answer returns up the same
      stack;
    - else None: a genuinely unattended parent (a scheduled job, a non-interactive
      run_task) has nobody to ask, so the child keeps failing CLOSED. This never
      self-approves, it only reaches a real human.
    """
    handler = getattr(parent, "confirm_handler", None)
    if handler is not None:
        return handler
    if getattr(parent, "_interactive", False):
        return getattr(parent, "_confirm_tool", None)
    return None


def _isolated_verify_cmd(parent: Any, child_cwd: Path):
    """The exit-code oracle a worktree-isolated child should run at its own
    pre-done boundary, or None to leave it unverified.

    DESIGN CHOICE (stated, not silent): prefer the parent's own EXPLICIT
    verify_cmd when it has one, never override it with a different
    auto-detected command - that would be exactly the silent override of a
    user's own choice this project's own rule forbids. Only when the parent
    has none does this detect fresh against the CHILD's own worktree.

    Detecting fresh, rather than leaving it at None, is the load-bearing half:
    ``Agent.verify_cmd`` is None by default and STAYS None for the most common
    way a child gets spawned at all - a one-shot task-mode CLI session never
    sets it regardless of any flag (cli/_main.py keeps that case on its own
    outer ``--until`` loop instead; core.py's constructor comment says so).
    "Inherit only" would therefore leave most isolated children exactly as
    unverified as they are today. Detecting against the CHILD's tree, not the
    parent's, also matters on its own: that is where its diff actually lands,
    and its tooling (installed deps, config) can differ from the parent's.

    Best-effort: a child that cannot be given a verify_cmd should still be
    spawned rather than fail the whole dispatch over this convenience.
    """
    if getattr(parent, "verify_off", False) is True:
        return None
    inherited = getattr(parent, "verify_cmd", None)
    if inherited is not None:
        return inherited
    try:
        from ..verify import detect_verify_command
        return detect_verify_command(child_cwd)
    except Exception:                                          # noqa: BLE001
        return None


def inherited_child_kwargs(
    parent: Any,
    *,
    backend: Any,
    cwd: Path,
    name: str,
    max_turns: int,
    confirm_handler: Any,
    scope: Any = _INHERIT,
    role: Any = None,
    verify_cmd: Any = None,
) -> dict:
    """The kwargs every child Agent is constructed with, in one place.

    Shared by ``spawn_agent`` and by worktree-isolated parallel dispatch so the
    two cannot drift: a safety property added to one path but not the other is
    exactly the kind of gap that produced the scope hole this consolidates.

    A child must be no LESS confirmed than its parent: inherit the parent's
    confirmation posture instead of hardcoding auto_approve=True, or a parent that
    requires confirmation (auto_approve=False), is running --dry-run, or has a GUI
    confirm_handler wired up would still spawn a child that freely executes
    write_file/run_shell/git_push/etc. with zero confirmation. confirm_handler is
    a synchronous callback, so passing it through works even though the child runs
    non-interactively (run_task -> _loop(interactive=False)): the child calls it in
    the same call stack the parent's tool call is already on.

    A child must also be no MORE capable than its parent, along BOTH axes the
    parent is confined on:
     - restricted / disabled_tools: a restricted session cannot spawn a child that
       re-enables run_shell etc., which would be an RCE escape from a shareable
       key. (spawn_agent is itself disabled for a restricted session, so that half
       is belt-and-suspenders.)
     - scope: scope and restricted are independent request fields, and spawn_agent
       is only disabled for a RESTRICTED session, so a scoped, non-restricted
       session (the owner working under --scope) would otherwise spawn a child with
       no path confinement at all - the child could read and write anywhere under cwd.

    Note the two KINDS of argument here, because they behave differently:
    everything derived from *parent* is INHERITED (and read with getattr AND a
    default, because *parent* is whatever the caller passed and a duck-typed or
    partial parent must fall back rather than raise). Everything else - backend,
    cwd, name, max_turns, confirm_handler, role, verify_cmd - is PER-SPAWN and
    belongs to the individual call. *role* and *verify_cmd* in particular are
    arguments of the caller, not properties of the parent this helper can read
    with a bare getattr: *verify_cmd* differs by whether the child is
    worktree-isolated (see :func:`_isolated_verify_cmd`), which only the
    caller knows, so it is computed there and simply carried through here.

    This helper only ASSEMBLES kwargs. It does no toolset resolution: a role's
    narrowing is applied inside ``Agent`` after ``_apply_restricted_toolset``
    and after MCP/plugin/skill registration. Pre-computing a toolset here would
    move the narrowing BEFORE dynamic registration and silently let MCP/plugin
    tools through.

    *scope* defaults to inheriting the parent's. A caller may pass an explicit
    value, but OVERRIDING it with something broader would discard a narrowing the
    parent had, which is a confinement regression rather than isolation.
    Worktree-isolated dispatch still inherits: cwd is what confines the file
    tools there, so re-scoping would buy nothing and cost the parent's
    narrowing.
    """
    from ..audit import SessionMode as _SessionMode
    return dict(
        backend=backend,
        cwd=cwd,
        name=name,
        max_turns=max_turns,
        verbose=False,
        auto_approve=getattr(parent, "auto_approve", True),
        dry_run=getattr(parent, "dry_run", False),
        always_confirm=getattr(parent, "always_confirm", None),
        confirm_handler=confirm_handler,
        parent=parent,
        mode=getattr(parent, "mode", _SessionMode.PRIVACY),
        restricted=getattr(parent, "restricted", False),
        payer=getattr(parent, "payer", None),
        disabled_tools=getattr(parent, "disabled_tools", frozenset()),
        # A live SKILL.md allowed-tools restriction on the parent narrows the
        # child too, or a skill declaring spawn_agent would delegate its way out
        # of its own declaration. Passed as the ALLOWLIST for the same reason
        # role is passed by name (see the paragraph above): the child must apply
        # it after its own MCP/plugin/skill registration, not before.
        inherited_skill_tools=(parent.active_skill_tools()
                               if hasattr(parent, "active_skill_tools") else None),
        # The parent's value AND a flag saying it was inherited. The copy is the
        # confinement floor (it survives the parent reference going away); the
        # flag is what lets Agent.scope follow a scope TIGHTENED after this child
        # was spawned, which a bare copy froze out.
        scope=(getattr(parent, "scope", None) if scope is _INHERIT else scope),
        scope_inherited=(scope is _INHERIT),
        # Narrows FURTHER still: the role's allowlist is subtracted from the live
        # registry on top of the inherited disabled set, never in place of it, so
        # this line can only ever take capability away from the child.
        role=role,
        verify_cmd=verify_cmd,
        patch_mode=getattr(parent, "patch_mode", False) is True,
        language_context=_child_language_context(parent, cwd),
    )


def _child_language_context(parent: Any, cwd: Path):
    """The parent's language settings and toolchains for a child in *cwd*, or
    None when the parent has none (the child then resolves its own)."""
    ctx = getattr(parent, "language_context", None)
    if ctx is None:
        return None
    from ..toolchains import for_child
    return for_child(ctx, cwd, bool(getattr(parent, "restricted", False)))


def patch_mode_refusal(parent: Any, tool: str) -> Optional[ToolResult]:
    """The error *tool* returns when *parent* runs in patch mode, else None. A
    child's edits would not reach the parent's patch, so no child is spawned."""
    if getattr(parent, "patch_mode", False) is True:
        return ToolResult.error(
            f"{tool} is not available in patch mode: a sub-agent's edits would "
            "not be collected into this session's patch. Make the edits in this "
            "session instead.")
    return None


def background_terminal_refusal(parent: Any) -> Optional[str]:
    """Why a background sub-agent cannot start under *parent*, which confirms
    tools at the terminal, or None when it can. Also the check a caller makes
    BEFORE asking anyone to approve the spawn."""
    if (getattr(parent, "confirm_handler", None) is None
            and not getattr(parent, "auto_approve", True)):
        return (
            "spawn_agent_background: this session confirms tools at the terminal, "
            "and a background sub-agent cannot prompt there while you are still "
            "working. Use spawn_agent (synchronous) instead, or start the session "
            "with --yes to pre-approve.")
    return None


def inherit_session_state(parent: Any, child: Any) -> None:
    """Copy the confirmation state that is not a constructor argument from
    *parent* to *child*: whether untrusted content is in context, whether
    that re-arms confirmation, and whether an unattended run may use network
    tools."""
    child._untrusted_in_context = getattr(parent, "_untrusted_in_context", False) is True
    child.taint_rearms_confirm = getattr(parent, "taint_rearms_confirm", True) is not False
    child.unattended_network = getattr(parent, "unattended_network", False) is True


def child_backend(backend: Any, model: Any) -> tuple:
    """The backend a sub-agent asked to run on *model* uses.

    Returns ``(backend, detail, refused)``. The parent's *backend* with an
    empty detail when no other model is asked for. ``refused`` is True, with
    the parent's backend, when the parent cannot offer another model: it
    declares ``supports_model_override = False`` (a session answered by
    another instance, or a server that is not a localm), and the caller
    reports it. Otherwise the parent's own ``for_model(model)``: the same
    server, TLS setting, pinning and credential, only the model changed. A
    backend that cannot be built gives the parent's backend and a detail line
    the caller shows."""
    if not model or model == getattr(backend, "model_id", None):
        return backend, "", False
    if (not getattr(backend, "supports_model_override", True)
            or not callable(getattr(backend, "for_model", None))):
        return backend, (f"requested model '{model}' is not available to this "
                         "session's sub-agents; ran on the parent's model "
                         "instead"), True
    try:
        return backend.for_model(model), "", False
    except Exception as exc:
        return backend, model_fallback_detail(model, exc), False


def model_not_registered(exc: BaseException) -> bool:
    """Whether *exc* is a localm server's answer that the requested model is
    not registered: a ``CoderServerError`` carrying HTTP status 404."""
    from ..backends.http import CoderServerError
    return isinstance(exc, CoderServerError) and exc.status == 404


def model_fallback_detail(model: Any, exc: BaseException) -> str:
    """The detail line for a child whose requested *model* the server refused."""
    return (f"requested model '{model}' unavailable ({exc}); "
            "ran on the parent's model instead")


def child_turns_refusal(max_turns: Any, tool: str) -> Optional[ToolResult]:
    """The error for a sub-agent turn limit that is not a whole number of 1 or
    more (an ``int``, a float with no fraction, or a string of either; see
    ``turn_limit.validate_max_turns``), or None. A sub-agent always has a turn
    limit."""
    from ..turn_limit import validate_max_turns
    try:
        n = validate_max_turns(max_turns)
    except ValueError:
        n = 0
    if n < 1:
        return ToolResult.error(
            f"{tool}: max_turns must be a whole number of 1 or more, got "
            f"{max_turns!r}. A sub-agent always has a turn limit.")
    return None


def _prepare_child(
    cwd: Path,
    task: str,
    name: str,
    files: Optional[list],
    model: Optional[str],
    max_turns: int,
    role: Optional[str],
    parent: Any,
    *,
    confirm_handler: Any,
    tool: str,
    isolated: bool = False,
):
    """Build the child Agent and its full task, shared by BOTH spawn paths.

    Returns ``(child, full_task)`` on success or ``(None, ToolResult)`` on a
    failure the caller should return verbatim.

    ONE construction path. Every safety property a child needs - scope, role,
    restricted/disabled_tools, the confirmation posture - flows through
    ``inherited_child_kwargs``. A second, parallel construction site is what
    introduced the scope hole and then the role hole, so the background variant
    reuses this rather than assembling its own kwargs.

    *isolated* gates whether this child gets its own exit-code oracle (see
    :func:`_isolated_verify_cmd`). Only ``spawn_agent_background`` sets it: a
    worktree-isolated child's diff lands in a tree the PARENT's own pre-done
    verify_cmd (if any) never sees, so without an oracle of its own it can
    finish and report ok on a diff nothing ever checked. The synchronous
    ``spawn_agent`` child shares the parent's cwd, so whatever the parent
    itself verifies at ITS pre-done boundary already covers the child's
    writes too - giving it a second, redundant oracle would only run the same
    check twice for no gain.
    """
    refusal = patch_mode_refusal(parent, tool)
    if refusal is not None:
        return None, refusal
    refusal = child_turns_refusal(max_turns, tool)
    if refusal is not None:
        return None, refusal

    from ..roles import resolve_role
    try:
        resolve_role(role)
    except ValueError as exc:
        return None, ToolResult.error(f"{tool}: {exc}")

    from ..agent import Agent

    backend, override_note, refused = child_backend(parent.backend, model)
    if refused:
        return None, ToolResult.error(
            f"{tool}: this session runs every sub-agent on its own model "
            f"({backend.model_id}); the 'model' override is not available "
            "here. Call again without 'model'.")

    preload_text = ""
    if files:
        # Only a list is read; any other container is refused before a read.
        # See test_a_non_list_files_value_never_reaches_a_child.
        if not isinstance(files, list):
            return None, ToolResult.error(
                f"{tool}: 'files' must be a list of paths, "
                f"got {type(files).__name__}")
        failed: list[str] = []
        for fp in files:
            r = tool_read_file(cwd, fp)
            if not r.ok:
                failed.append(f"{fp}: {r.output}")
                continue
            preload_text += f"\n{r.output}\n"
        if failed:
            # Fail BEFORE spawning: silently feeding the read error to the
            # child as "file content" poisons its context, and the parent is
            # the one who can fix the path and retry.
            return None, ToolResult.error(
                f"{tool}: could not pre-load file(s):\n  " + "\n  ".join(failed))

    full_task = task
    if preload_text:
        full_task = f"Context files:\n{preload_text}\n\nTask:\n{task}"

    child: Any = Agent(**inherited_child_kwargs(
        parent, backend=backend, cwd=cwd, name=name, max_turns=max_turns,
        confirm_handler=confirm_handler, role=role,
        verify_cmd=_isolated_verify_cmd(parent, cwd) if isolated else None,
    ))
    inherit_session_state(parent, child)
    child.model_override_note = override_note
    return child, full_task


def tool_spawn_agent(
    cwd: Path,
    task: str,
    name: str = "subagent",
    files: Optional[list] = None,
    model: Optional[str] = None,
    max_turns: int = 10,
    role: Optional[str] = None,
    _parent_agent: Optional[Any] = None,
) -> ToolResult:
    """
    Spawn a child Agent with a focused task.

    The child inherits the parent's backend (or uses ``model`` if given),
    gets ``files`` pre-loaded into its first user message, and runs until
    it produces a final answer or ``max_turns`` is reached.

    ``role`` selects a preset (reviewer / researcher / test-writer) that gives the
    child a focused mission AND narrows its toolset to that role's allowlist. The
    narrowing is strictly subtractive on top of everything the parent already
    forbids, so a role can only ever remove capability (see roles.py). Without a
    role the child keeps the parent's full toolset, as before.

    Returns the child agent's final response as a string.
    """
    if _parent_agent is None:
        return ToolResult.error("spawn_agent requires a running parent agent")

    # Validation (unknown role -> error, not a quiet full-capability child) and
    # construction both live in the shared helper, so this path and the
    # background one cannot drift.
    child, prepared = _prepare_child(
        cwd, task, name, files, model, max_turns, role, _parent_agent,
        confirm_handler=_inherited_confirm_handler(_parent_agent),
        tool="spawn_agent",
    )
    if child is None:
        return prepared
    full_task = prepared
    sink = (_parent_agent.child_progress_sink(name)
            if hasattr(_parent_agent, "child_progress_sink") else None)
    if sink is not None:
        child.report_progress = True
        child.progress_sink = sink
        child.work_sink = _parent_agent.child_progress_sink(name, work=True)

    try:
        result_text = child.run_task(full_task)
    except Exception as exc:
        if not (model and child.backend is not _parent_agent.backend
                and model_not_registered(exc)):
            raise
        child.close()
        retry: Any
        retask: Any
        retry, retask = _prepare_child(
            cwd, task, name, files, None, max_turns, role, _parent_agent,
            confirm_handler=_inherited_confirm_handler(_parent_agent),
            tool="spawn_agent",
        )
        if retry is None:
            return retask
        child = retry
        child.model_override_note = model_fallback_detail(model, exc)
        if sink is not None:
            child.report_progress = True
            child.progress_sink = sink
            child.work_sink = _parent_agent.child_progress_sink(name, work=True)
        result_text = child.run_task(retask)
    turns_used  = child.turns

    # Fold the child's changed-files + failure trace into the parent so a
    # delegation-heavy session still reflects at close (audit cluster 11): the
    # child is never close()d and shares this cwd, so without this the parent's
    # episode omits all delegated work and its failures. Best-effort - never let
    # episodic bookkeeping break the tool.
    try:
        _parent_agent._absorb_child_state(child, name)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("coder: what sub-agent %a did could not be added to the record (%s: %s)",
                       name, type(e).__name__, e)

    # A sub-agent may have fetched untrusted web / MCP content and quoted it
    # verbatim in its summary; that text re-enters the PARENT loop as a (trusted)
    # spawn_agent result. Defang frame markers + chat-template control tokens in
    # it so the child cannot - knowingly or not - forge a role/frame boundary in
    # the parent. This is the structural-forgery half of provenance hardening; we
    # do not wrap it in the untrusted fence, so the parent can still act on a
    # legitimate delegated result (the child runs its own fence internally).
    from localm.textguard import compose, untrusted_span
    # ASK THE CHILD whether it succeeded. run_task RETURNS its failure message
    # rather than raising, so arriving here is not success: a child that hit
    # max_turns or tripped its circuit breaker was reported to the model as
    # "finished", and ToolResult.success additionally CLEARS the parent's per-tool
    # failure streak. The ToolResult below stays a success even when child_ok is
    # False, so a failed child never counts toward the parent's failure breaker;
    # the child's own text carries the cause, and the summary must not claim an
    # outcome the child did not reach.
    denied = list(getattr(child, "denied_unconfirmed", None) or [])
    note = _override_note_line(child, name)
    if denied:
        from ..runner import describe_denied
        note += f"[sub-agent '{name}': {describe_denied(denied)}]\n\n"
    return ToolResult.success(
        compose(note, untrusted_span(result_text)),
        summary=f"sub-agent '{name}' {verdict(end_of(child))} {turns_used} turn(s)"
                + (f", {len(denied)} tool call(s) denied" if denied else ""),
        **agent_facts(end_of(child), turns_used),
    )


def agent_facts(end: str, turns: int) -> dict:
    """The outcome and the reason of a sub-agent that ended with *end* after
    *turns*."""
    code = {FINISHED: "agent_finished", TESTS_FAIL: "agent_tests_fail",
            STOPPED: "agent_stopped"}.get(end, "agent_not_finished")
    return {"outcome": "" if end in (FINISHED, TESTS_FAIL) else INCOMPLETE,
            "why": because(code, n=turns)}


def _override_note_line(child: Any, name: str) -> str:
    """The line telling the parent its sub-agent's requested model could not be
    used, or an empty string."""
    detail = getattr(child, "model_override_note", "")
    if not isinstance(detail, str) or not detail:
        return ""
    return f"[sub-agent '{name}': {detail}]\n\n"


def _isolate_child(cwd: Path, name: str):
    """Create a git worktree for a background child, mirroring dispatch_parallel.

    Returns ``(child_cwd, info, error)``. *info* carries what the teardown and the
    parent's change-set record need; *error* is a ToolResult when isolation is
    impossible and the spawn must be refused.

    A background child MUST be isolated. A synchronous child sharing the parent's
    cwd is merely untidy - the parent is blocked, so nobody else is writing. A
    BACKGROUND child writing into the parent's working tree while the parent keeps
    editing is a data race on the user's files, which is exactly why worktree
    isolation was a prerequisite for this feature rather than a nicety.
    """
    import uuid

    from ..child_limit import MAX_CONCURRENT_CHILDREN  # noqa: F401  (doc anchor)
    from .git import WORKTREE_PREFIX, WORKTREE_SUBDIR, _git, git_repo_root, git_worktree_add
    from .parallel import _safe_label

    repo = git_repo_root(cwd)
    if repo is None:
        return None, None, ToolResult.error(
            "spawn_agent_background needs a git repository: the child runs in its "
            "own worktree so it cannot race your files. Use spawn_agent "
            "(synchronous) outside a repo.")

    base_sha, ok = _git(repo, "rev-parse", "HEAD")
    if not ok:
        return None, None, ToolResult.error(
            f"'{repo}' has no commits yet, so there is nothing to base an "
            "isolated worktree on. Make an initial commit first.")
    base_sha = base_sha.splitlines()[0].strip()

    run_id = uuid.uuid4().hex[:8]
    label = _safe_label(name) or "child"
    worktree = repo / WORKTREE_SUBDIR / f"{WORKTREE_PREFIX}{label}-{run_id}"
    branch = f"coder/{label}-{run_id}"
    out, ok = git_worktree_add(repo, worktree, branch, base_sha)
    if not ok:
        return None, None, ToolResult.error(
            f"spawn_agent_background: could not create an isolated worktree: {out}")

    # Mirror the parent's position WITHIN the repo, so an inherited scope glob
    # like "src/**" still means the same thing and the child's reach is not
    # widened to the worktree root.
    try:
        rel = cwd.resolve().relative_to(repo.resolve())
        rel_cwd = None if str(rel) == "." else rel
    except ValueError:
        rel_cwd = None
    child_cwd = worktree / rel_cwd if rel_cwd else worktree

    return child_cwd, {"repo": repo, "worktree": worktree, "branch": branch,
                       "base": base_sha, "run_id": run_id, "name": name}, None


def _drop_empty_child_branch(repo: Path, branch: str, base: str, out: dict) -> None:
    """Delete a background child's *branch* when it carries no commit beyond
    *base*, and record the outcome in *out*: ``branch`` becomes None and
    ``branch_deleted`` names it; a branch with commits is kept and
    ``branch_kept`` is True. The ref is removed only while it still points at
    *base* (``git update-ref -d <ref> <base>``), so a commit landing in between
    keeps it. A failed check or deletion keeps the branch and adds a
    ``cleanup_warning``. Caller must have removed the child's worktree first."""
    from .git import _git

    count, ok = _git(repo, "rev-list", "--count", f"{base}..refs/heads/{branch}")
    if not ok or not count.strip().isdigit():
        prior = out.get("cleanup_warning")
        msg = f"could not check branch '{branch}' for commits: {count}"
        out["cleanup_warning"] = f"{prior}; {msg}" if prior else msg
        return
    if int(count.strip()) > 0:
        out["branch_kept"] = True
        return
    deleted, dok = _git(repo, "update-ref", "-d", f"refs/heads/{branch}", base)
    if not dok:
        prior = out.get("cleanup_warning")
        msg = f"could not delete the empty branch '{branch}': {deleted}"
        out["cleanup_warning"] = f"{prior}; {msg}" if prior else msg
        return
    out["branch"] = None
    out["branch_deleted"] = branch


def unapproved_programs(parent, worktree: Path) -> str:
    """Why no git may run in a finished child's *worktree*, "" when it may: its
    git settings now start programs *parent* has no approval for. Without a
    *parent* nobody approved any."""
    from .git import git_programs, git_start_note
    programs = git_programs(worktree)
    if not programs or (parent is not None and parent.dispatched_programs_allowed(programs, worktree)):
        return ""
    return (f"the work was not committed and stays in {worktree}: "
            f"{git_start_note(programs)} Nobody approved that. Look at that folder's "
            "git settings before you use git there.")


def _finalize_isolated_child(info: dict, parent=None):
    """Teardown closure: commit the child's work, capture its diff, remove its
    worktree. Runs on the JOB's worker thread; touches no parent state. A
    worktree whose git settings start unapproved programs is left as it is
    (:func:`unapproved_programs`), unless a person approved *parent*'s dispatch,
    which covers everything the child does.

    Branch durable, worktree transient - the same contract dispatch_parallel uses:
    returning a path to a directory we just deleted would be useless, and leaving
    worktrees behind is the scar this repo already has.
    """
    def _finalize(child) -> dict:
        from .base import _truncate
        from .git import (
            _git, git_commit_all_in, git_prune_child_worktrees, git_worktree_remove,
        )

        worktree, repo, base = info["worktree"], info["repo"], info["base"]
        out: dict = {"branch": info["branch"], "base": base,
                     "worktree": str(worktree), "file_count": 0, "diff": ""}

        refusal = "" if parent is not None and not parent.auto_approve and not parent.run_nothing else (
            unapproved_programs(parent, worktree))
        if refusal:
            out["cleanup_warning"] = refusal
            return out
        msg = f"coder background child '{info['name']}' ({info['run_id']})"
        committed, ok = git_commit_all_in(worktree, msg)
        if not ok:
            out["cleanup_warning"] = f"could not commit child work: {committed}"
        else:
            diff, dok = _git(worktree, "diff", base, "HEAD", "--stat", "-p",
                             timeout=30)
            if dok:
                out["diff"], _ = _truncate(diff)
                names, nok = _git(worktree, "diff", "--name-only", base, "HEAD",
                                  timeout=30)
                out["file_count"] = (
                    len([ln for ln in names.splitlines() if ln.strip()])
                    if nok and names != "(no output)" else 0)
            else:
                out["cleanup_warning"] = f"could not read the child's diff: {diff}"

        removed, rok = git_worktree_remove(repo, worktree)
        if not rok:
            # A failed removal is REAL - a dirty tree, or a process still holding
            # it. Report it so the operator can reap it; never --force past it.
            prior = out.get("cleanup_warning")
            out["cleanup_warning"] = f"{prior}; {removed}" if prior else removed
        else:
            _drop_empty_child_branch(repo, info["branch"], base, out)
        # SCOPED prune, and its outcome is reported rather than discarded. A bare
        # `git worktree prune` is repo-wide and would drop the record of a USER's
        # worktree that merely sits on an unmounted drive; and swallowing the
        # result made a failed prune invisible.
        pruned, pok = git_prune_child_worktrees(repo)
        if not pok:
            prior = out.get("cleanup_warning")
            out["cleanup_warning"] = f"{prior}; {pruned}" if prior else pruned
        return out

    return _finalize


def tool_spawn_agent_background(
    cwd: Path,
    task: str,
    name: str = "subagent",
    files: Optional[list] = None,
    model: Optional[str] = None,
    max_turns: int = 10,
    role: Optional[str] = None,
    _parent_agent: Optional[Any] = None,
) -> ToolResult:
    """
    Start a sub-agent in the BACKGROUND and get a job id back immediately.

    Same child as ``spawn_agent`` - same inherited scope, role, restrictions and
    confirmation posture - but the parent does not wait for it. Poll with
    ``check_agent_job``; a finished job is also folded into the parent
    automatically at the start of its next turn.

    CONFIRMATION HAPPENS ONCE, AT DISPATCH. This tool is destructive, so starting
    a background sub-agent goes through the confirmation gate exactly like
    ``spawn_agent``. But a backgrounded child cannot come back and ask: the
    single approval you give here covers EVERYTHING the child later does -
    every write, shell command and git operation, for its whole run. That is a
    real widening compared with the synchronous ``spawn_agent``, where a child
    reaches the same human mid-run. It is the background extension of the
    invariant already stated for the synchronous path: an unattended parent has
    nobody to ask, so it must fail closed rather than self-approve. Hence the
    refusal below when no confirmation channel exists at all - this never
    self-approves, it declines to start.

    ``kill_shell_job`` with the job id stops it: the child runs no further
    tool call and ends when its current reply is finished.
    """
    if _parent_agent is None:
        return ToolResult.error(
            "spawn_agent_background requires a running parent agent")
    refusal = (patch_mode_refusal(_parent_agent, "spawn_agent_background")
               or child_turns_refusal(max_turns, "spawn_agent_background"))
    if refusal is not None:
        return refusal

    # REFUSE TO LAUNCH when there is no channel to ask on, rather than launching
    # and relying on the child hitting the fail-closed branch later. The
    # synchronous path may borrow the parent's terminal precisely BECAUSE the
    # parent is blocked on the same call stack; a background child has no such
    # claim - the parent may be mid-turn or streaming to a browser - so
    # inheriting the terminal prompt (_confirm_tool) is specifically forbidden
    # here. An explicit confirm_handler (GUI/web) is a real async channel and is
    # fine; auto_approve means the user already said yes to everything.
    explicit_handler = getattr(_parent_agent, "confirm_handler", None)
    terminal_refusal = background_terminal_refusal(_parent_agent)
    if terminal_refusal is not None:
        return ToolResult.error(terminal_refusal)

    # The AUTHORITATIVE ceiling: one shared gate across every kind of concurrent
    # child, so background jobs and worktree-isolated parallel dispatch cannot
    # each admit their own quota and jointly overrun the box. Taken BEFORE the
    # worktree so a refusal costs no filesystem work; released when the job
    # FINISHES (see AgentJob._finish), not when it is submitted.
    from ..child_limit import describe_holders, release, try_acquire
    token = try_acquire("background", name)
    if token is None:
        return ToolResult.error(
            "spawn_agent_background: the concurrent sub-agent limit is full "
            f"({describe_holders()}). Wait for one to finish, or run this task "
            "with spawn_agent instead.")

    from ..background import AgentJob, get_registry
    from .git import git_worktree_remove
    child_cwd = info = None
    try:
        child_cwd, info, iso_error = _isolate_child(cwd, name)
        if iso_error is not None:
            release(token)
            return iso_error

        child, prepared = _prepare_child(
            child_cwd, task, name, files, model, max_turns, role, _parent_agent,
            confirm_handler=explicit_handler, tool="spawn_agent_background",
            isolated=True,
        )
        if child is None:
            git_worktree_remove(info["repo"], info["worktree"])
            release(token)
            return prepared
        full_task = prepared
        child.detached = True
        # Make the child's location introspectable, as dispatch_parallel does.
        child.worktree_path = str(info["worktree"])
        child.worktree_branch = info["branch"]

        retry_cwd, worktree_path, worktree_branch = (
            child.cwd, child.worktree_path, child.worktree_branch)

        def _fallback(exc: BaseException):
            if not (model and child.backend is not _parent_agent.backend
                    and model_not_registered(exc)):
                return None
            retry: Any
            retask: Any
            retry, retask = _prepare_child(
                retry_cwd, task, name, files, None, max_turns, role,
                _parent_agent, confirm_handler=explicit_handler,
                tool="spawn_agent_background", isolated=True)
            if retry is None:
                return None
            retry.detached = True
            retry.worktree_path = worktree_path
            retry.worktree_branch = worktree_branch
            return retry, retask, model_fallback_detail(model, exc)

        job = get_registry().submit(
            lambda: AgentJob(child, full_task, label=name, token=token,
                             fallback=_fallback,
                             finalize=_finalize_isolated_child(info, _parent_agent),
                             # Attributed to the PARENT's session, not the
                             # child's own agent: the child is an implementation
                             # detail of this call, and the session that asked
                             # for the work is the one that must be able to list
                             # it. (The child inherits the same id anyway, via
                             # Agent.__init__'s parent lookup - taken from the
                             # parent here so it holds even for a child built
                             # some other way.)
                             owner=getattr(_parent_agent, "job_owner", None)),
            kind="agent")
    except Exception as exc:                          # noqa: BLE001 - reported
        # Never leak the slot OR the worktree when the submit is refused or the
        # factory raises.
        if info is not None:
            try:
                git_worktree_remove(info["repo"], info["worktree"])
            except Exception:
                pass
        release(token)
        return ToolResult.error(f"spawn_agent_background: {exc}")

    return ToolResult.success(
        _override_note_line(child, name) +
        f"Started sub-agent '{name}' in the background as {job.id}, isolated in "
        f"its own worktree on branch '{info['branch']}'.\n"
        f"Check it with check_agent_job('{job.id}'); its result is also folded "
        "in automatically at the start of a later turn. Its changes land on that "
        "branch and are NEVER merged into your working tree automatically. "
        "It is stopped when localm exits, which for a one-shot run is right "
        "after your final answer.",
        summary=f"sub-agent '{name}' started in background ({job.id})",
    )


def tool_check_agent_job(cwd: Path, job_id: str) -> ToolResult:
    """
    Check a background sub-agent started by ``spawn_agent_background``.

    Safe to call repeatedly, and a pure read - it never confirms, never mutates
    the job, and never removes it, so polling after the result has already been
    folded in still works.
    """
    from ..background import get_registry

    registry = get_registry()
    job = registry.get(job_id)
    if job is None or job.kind != "agent":
        known = registry.ids(kind="agent")
        hint = ("; running or recent: " + ", ".join(known)) if known else \
               "; no background sub-agents have been started this session"
        return ToolResult.error(f"no background sub-agent '{job_id}'{hint}")

    st = job.status()
    state = st["state"]
    if state == "running":
        return ToolResult.success(
            f"sub-agent '{st['label']}' ({job_id}) is still running "
            f"({job.elapsed():.0f}s so far).",
            summary=f"{job_id}: running", why=because("job_running"))

    result = st.get("result") or {}
    if st.get("error"):
        return ToolResult.success(
            f"sub-agent '{st['label']}' ({job_id}) FAILED: {st['error']}",
            summary=f"{job_id}: {state}", why=because("agent_failed"))

    body = result.get("summary") or "(no output)"
    warn = ("\nwarnings: " + "; ".join(st["warnings"])) if st.get("warnings") else ""
    if result.get("branch_deleted"):
        warn += (f"\nIts branch '{result['branch_deleted']}' had no commits and "
                 "was deleted.")
    elif result.get("branch_kept") and result.get("branch"):
        warn += f"\nIts work is committed on branch '{result['branch']}', which was kept."
    # A job reaches a terminal state whenever its thread returned, and run_task
    # RETURNS its failure message rather than raising, so "the job ended" is not
    # "the sub-agent succeeded". Report the child's OWN verdict: this is the
    # model's polling surface, and telling it a child that hit max_turns
    # "finished" would be a false ok.
    # The ToolResult itself stays a success - the POLL worked; it is the child
    # that did not - so a poll never counts toward the tool-failure breaker.
    said = ("was stopped (kill_shell_job) after" if state == "killed"
            else verdict(end_in(result)))
    from localm.textguard import compose, untrusted_span
    return ToolResult.success(
        compose("sub-agent '", untrusted_span(st["label"]),
                f"' ({job_id}) {said} {result.get('turns', 0)} turn(s):\n\n",
                body, warn),
        summary=f"{job_id}: {state}",
        why=agent_facts(STOPPED if state == "killed" else end_in(result),
                        result.get("turns", 0))["why"])
