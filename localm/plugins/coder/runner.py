# SPDX-License-Identifier: AGPL-3.0-or-later
"""
One-shot coder runs, shared by the CLI and the in-process MCP tool.

``resolve_task_config`` turns a project directory plus caller overrides into
the settings a run needs: the project's ``.localcoder/config.toml`` first, then
the same defaults the CLI applies. ``build_agent`` constructs the Agent from
them, ``run_single_task`` runs one task and reports the outcome, and
``finish_agent`` closes it. The CLI wires its flags into these; the MCP server
calls them with an engine it already holds.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from .agent import Agent
from .agent.persistence import drop_created_and_deleted
from .agent.constants import EXECUTES_PROJECT_CODE
from .audit import SessionMode, parse_mode
from .providers import Payer
from .display import print_warning
from .run_end import NOT_FINISHED, STOPPED, end_of
from .project_config import load_project_config

DEFAULT_MAX_TURNS = 40

# Grace after a timed-out run is cancelled before it is reported as abandoned
# (still winding down: the tool call in flight is killed or refused, the loop
# stops at its next check, then the agent closes).
STOP_GRACE_SECONDS = 30.0


class InvalidSessionMode(ValueError):
    """The requested session mode is not one of privacy, log or full."""


@dataclass(frozen=True)
class TaskConfig:
    """Resolved settings for one coder run."""
    model: Optional[str]
    max_turns: int
    auto_approve: bool
    always_confirm: frozenset
    session_mode: SessionMode
    gen_kw: dict


@dataclass(frozen=True)
class TaskResult:
    """Outcome of one task: the agent's final text plus its counters.

    ``end`` says how it ended (``run_end.end_of``) and ``success`` is True only
    for ``finished``. ``denied`` lists the tool calls denied for want of a
    confirmation:
    those calls as ``(tool name, reason)``, reason ``"lenient"`` (the call was
    not in the <tool_call> format), ``"unconfirmable"`` (the tool always
    needs a confirmation this run could not give), ``"kept-job"``,
    ``"repository-programs"`` (git would start programs the repository names),
    ``"localm-data"`` (it reaches localm's own data, which needs an approval)
    or ``"localm-restricted"`` (a restricted session, refused that data);
    ``"untrusted-content"`` and ``"no-right"`` (a restricted run) too. A denied call that later
    ran with identical arguments is not listed. A sub-agent's denied calls
    are listed with their tool name prefixed ``sub-agent:``."""
    success: bool
    response: str
    turns: int
    total_tokens: int
    timed_out: bool = False
    denied: tuple[tuple[str, str], ...] = ()
    end: str = NOT_FINISHED

    def as_dict(self) -> dict:
        return {
            "success": self.success,
            "end": self.end,
            "response": self.response,
            "turns": self.turns,
            "total_tokens": self.total_tokens,
            "denied": [{"tool": name, "reason": reason} for name, reason in self.denied],
        }


_DENIED_REASONS = {
    "lenient": ("the call was not written in the <tool_call> format, and a "
                "loosely formatted call needs a confirmation an unattended "
                "run cannot give"),
    "unconfirmable": ("the tool needs a confirmation an unattended run cannot "
                      "give"),
    "repository-programs": ("this repository's git settings start programs on it, "
                            "which needs your yes (--yes, or yes with --coder-shell "
                            "in an MCP task)"),
    "kept-job": ("stopping a background job the user kept running needs the "
                 "user's approval, which an unattended run cannot give"),
    "localm-data": ("the call reaches LocaLM's own data and needs an approval "
                    "an unattended run cannot give"),
    "localm-restricted": "a restricted session may not touch LocaLM's own data",
    "no-right": "this run has no right to it",
}


def describe_denied(denied) -> str:
    """One paragraph naming every denied call and why, or "" when none.

    Each entry of *denied* is ``(tool name, reason)`` as in
    ``TaskResult.denied``. Nothing a denied call would have done happened,
    and the text says so."""
    if not denied:
        return ""
    counts: dict[tuple[str, str], int] = {}
    for name, reason in denied:
        counts[(name, reason)] = counts.get((name, reason), 0) + 1
    parts = []
    for (name, reason), n in counts.items():
        times = f" x{n}" if n > 1 else ""
        parts.append(f"{name}{times}: {_DENIED_REASONS.get(reason, reason)}")
    total = sum(counts.values())
    calls = "call was" if total == 1 else "calls were"
    return (f"{total} tool {calls} denied and did not run, so nothing "
            f"{'it' if total == 1 else 'they'} would have done happened: "
            + "; ".join(parts) + ".")


def _project_model(proj_cfg: dict) -> Optional[str]:
    """The project config's ``model`` as the registry calls it now. The name is a
    stored reference, so it resolves through ``model_ids.stored_to_current`` with
    the file's ``model_refs``, like every other stored model name."""
    stored = proj_cfg.get("model")
    if not isinstance(stored, str) or not stored:
        return stored
    from localm.config import model_index
    from localm.model_ids import stored_to_current
    return stored_to_current(stored, proj_cfg.get("model_refs"), model_index())


def resolve_task_config(work_dir: Path, *, model: Optional[str] = None,
                        max_turns: Optional[int] = None,
                        max_tokens: Optional[int] = None,
                        temperature: Optional[float] = None,
                        seed: Optional[int] = None, yes: bool = False,
                        interactive_confirm: bool = False,
                        mode: Optional[str] = None,
                        unattended: bool = False) -> TaskConfig:
    """Resolve a run's settings: explicit arguments win, then the project's
    ``.localcoder/config.toml``, then the defaults.

    With *unattended*, a project ``mode`` that would persist more than the mode
    configured without the project file is ignored (see
    ``localm.audit.effective_unattended_mode``), and so is the project's
    ``auto_approve``. ``auto_approve``, ``verify``, ``model`` and a widening
    ``mode`` apply only once the project is trusted (``load_project_config``).

    Raises ``ProjectConfigUnreadable`` when the project config exists but
    cannot be read, and ``InvalidSessionMode`` for an unknown mode."""
    from .demands import project_demands
    proj_cfg, demands = load_project_config(work_dir), project_demands(work_dir)
    if model is None:
        model = _project_model(proj_cfg)
    if max_turns is None:
        max_turns = int(demands.values.get("max_turns", DEFAULT_MAX_TURNS))
    if not yes and not unattended and proj_cfg.get("auto_approve"):
        yes = True
    always_confirm = set(demands.always_confirm)
    if interactive_confirm:
        always_confirm.add(EXECUTES_PROJECT_CODE)
    if mode is None and unattended:
        project_mode = proj_cfg.get("mode")
        if project_mode is not None:
            try:
                parse_mode(project_mode)
            except ValueError as exc:
                raise InvalidSessionMode(str(exc)) from exc
        from localm.audit import effective_unattended_mode
        mode = effective_unattended_mode("coder", cwd=work_dir).value
    if mode is None:
        mode = proj_cfg.get("mode")
    if mode is None:
        from localm.audit import effective_mode
        mode = effective_mode("coder").value
    try:
        session_mode = parse_mode(mode)
    except ValueError as exc:
        raise InvalidSessionMode(str(exc)) from exc
    typed = {"temperature": temperature, "max_tokens": max_tokens, "seed": seed}
    gen_kw = {**demands.values, **{k: v for k, v in typed.items() if v is not None}}
    gen_kw.pop("max_turns", None)
    return TaskConfig(model=model, max_turns=max_turns, auto_approve=yes,
                      always_confirm=frozenset(always_confirm),
                      session_mode=session_mode, gen_kw=gen_kw)


def unattended_shell_gated(task: str, auto_approve: bool) -> bool:
    """True when a one-shot task runs without ``--yes``: every tool that runs
    project code (``ToolDef.executes_project_code``) then needs a confirmation
    the run cannot give, so it is denied."""
    return bool(task) and not auto_approve


def build_agent(backend, work_dir: Path, *, task: str, max_turns: int,
                auto_approve: bool, always_confirm, session_mode: SessionMode,
                gen_kw: Optional[dict] = None, verbose: bool = False,
                dry_run: bool = False, scope: Optional[str] = None,
                custom_instructions: Optional[str] = None, verify_cmd=None,
                browser_enabled: bool = False, on_event=None,
                server_side: bool = False,
                allow_network: bool = False,
                language_context=None,
                payer: Optional[Payer] = None, schedules=None) -> Agent:
    """Construct the Agent for a session the way the CLI does.

    A one-shot task auto-approves file writes; without ``auto_approve``
    ``EXECUTES_PROJECT_CODE`` is added to ``always_confirm`` so an unattended
    run denies every tool that runs project code instead of executing it
    unconfirmed. Only ``auto_approve`` (``--yes``) turns off the re-armed
    confirmation after untrusted content (``taint_rearms_confirm``).

    ``server_side`` marks an agent that runs inside the server (the MCP
    ``run_coder_task`` tool): a backend 401 fails the turn instead of asking for
    a key on the server's console.

    ``allow_network`` (``localm coder --allow-network``) lets network tools run
    without asking under net_mode "ask" when nobody can be asked. The agent's
    ``unattended_network`` is that flag OR the ``coder_unattended_network``
    setting being "allow" (:func:`unattended_network_setting`). net_mode "off"
    still refuses them, and a run that can ask still asks.

    ``language_context`` is the session's ``toolchains.LanguageContext``
    (``toolchains.session_context``); None resolves it from the project on
    first use.

    ``schedules`` (``schedules.Schedules``) lets the model set up jobs; pass it only
    when somebody answers the questions about them.

    ``payer`` (``providers.Payer``) is whose Claude and OpenAI keys the agent
    may spend; None gives its reviewer no provider key."""
    always_confirm = set(always_confirm or ())
    if unattended_shell_gated(task, auto_approve):
        always_confirm = set(always_confirm) | {EXECUTES_PROJECT_CODE}
    agent = Agent(
        backend=backend,
        cwd=work_dir,
        name="localcoder",
        max_turns=max_turns,
        verbose=verbose,
        auto_approve=auto_approve or (task != ""),
        always_confirm=always_confirm,
        dry_run=dry_run,
        mode=session_mode,
        scope=scope,
        custom_instructions=custom_instructions,
        verify_cmd=verify_cmd,
        browser_enabled=browser_enabled,
        on_event=on_event,
        server_side=server_side,
        # Only the interactive REPL (no task) can answer a question or approve a plan.
        interactive_tools=not task,
        schedules=schedules,
        language_context=language_context,
        payer=payer,
        **(gen_kw or {}),
    )
    agent.taint_rearms_confirm = not auto_approve
    agent.unattended_network = bool(allow_network) or unattended_network_setting()
    return agent


def unattended_network_setting() -> bool:
    """True when the ``coder_unattended_network`` setting is "allow".

    Any other value, or a config that cannot be read, is False (deny)."""
    try:
        from localm.config import load_config
        value = load_config().get("coder_unattended_network", "deny")
    except Exception as e:                                  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("coder_unattended_network could not be read, network "
                       "tools stay denied for unattended runs: %r", e)
        return False
    return str(value).strip().lower() == "allow"


def warn_unfinished_background(agent) -> None:
    """Report background sub-agents this one-shot run is leaving behind.

    The turn-boundary drain only fires at the START of a turn, so a child that is
    still running (or that finished after the final turn) is never folded in.
    Ending silently would drop work the user explicitly asked for. What survives
    is stated exactly: a committed branch does, a running child does not. Only
    this run's own jobs are reported and drained: the registry is process-wide
    and another run's completions belong to that run.
    """
    try:
        from .background import get_registry
        registry = get_registry()
        owner = getattr(agent, "job_owner", None)
        running = [j for j in registry.list_status(kind="agent", owner=owner)
                   if j["state"] == "running"]
        pending = registry.drain_finished(kind="agent", owner=owner)
    except Exception:
        return

    # Completions evicted before any drain saw them. Its OWN try, after the drain:
    # drain_finished CONSUMES, so a failure folded into the same try would discard
    # completions already handed over.
    try:
        lost = registry.take_dropped_undrained("agent", owner=owner)
    except Exception:
        lost = 0

    if lost:
        print_warning(
            f"{lost} background sub-agent completion(s) were discarded before "
            "they could be collected, so their results are lost.")
    for st in pending:
        branch = (st.get("result") or {}).get("branch")
        where = (f" Its work is committed on branch '{branch}'."
                 if branch else "")
        print_warning(
            f"background sub-agent '{st.get('label')}' ({st.get('id')}) finished "
            f"after the last turn, so its result was not folded into this run."
            f"{where}")
    for st in running:
        print_warning(
            f"background sub-agent '{st.get('label')}' ({st.get('id')}) is STILL "
            "RUNNING: this one-shot run has ended, so it is being stopped and "
            "its result will not be folded in. Use an interactive session for "
            "background delegation, or spawn_agent (synchronous) for a one-shot.")


def stop_unfinished_background(agent, reason: str = "the run that started it ended") -> int:
    """Cancel this run's background sub-agents that are still running, so a
    child never keeps writing after the run that asked for it has reported.
    Returns how many were cancelled. Best-effort, never raises."""
    stopped = 0
    try:
        from .background import get_registry
        registry = get_registry()
        owner = getattr(agent, "job_owner", None)
        for st in registry.list_status(kind="agent", owner=owner):
            if st.get("state") != "running":
                continue
            job = registry.get(st["id"])
            child = getattr(job, "child", None)
            cancel = getattr(child, "cancel", None)
            if callable(cancel):
                cancel(reason)
                stopped += 1
    except Exception:                                       # noqa: BLE001
        return stopped
    return stopped


def end_background_jobs(agent) -> list[str]:
    """End the background shell jobs of an unattended run (nobody can be
    asked): each stops with the run unless the choice for its folder is keep
    (``jobs_run.finish``). Each outcome is logged and returned. Never raises."""
    from localm.debuglog import logger
    try:
        from .jobs_run import finish
        lines = finish(agent)
    except Exception:                                       # noqa: BLE001
        logger.warning("coder: the background jobs of an unattended run could "
                       "not be ended", exc_info=True)
        return []
    for line in lines:
        logger.info("coder: background job %s", line)
    return lines


def warn_sensitive_changes(agent) -> None:
    """Surface test / CI-config edits so a green check over rewritten tests is
    reviewed, not trusted. Best-effort: never let this advisory break the
    session."""
    try:
        from .review_guard import classify_sensitive_changes, render_warning
        message = render_warning(classify_sensitive_changes(
            drop_created_and_deleted(agent.changed_files())))
        if message and message.strip() not in getattr(agent, "_sensitive_shown", ()):
            print_warning(message)
    except Exception as e:                                  # noqa: BLE001
        from localm.debuglog import logger
        logger.debug("sensitive-changes warning skipped: %r", e)   # See test_classify_sensitive_changes_tolerates_malformed_entries.


def browser_enabled() -> bool:
    """Whether a session that holds every capability may drive the browser:
    only the ``browser_enabled`` setting is left to check. An unreadable
    config answers False."""
    try:
        from localm.config import load_config
        return bool(load_config().get("browser_enabled", False))
    except Exception:
        return False


def run_single_task(agent: Agent, task: str, typed: Optional[Sequence[str]] = None) -> TaskResult:
    """Run one task to completion and report the outcome. A run in which a
    tool call was denied for want of a confirmation is not a success. A
    background sub-agent the run leaves behind is reported and then
    cancelled. *typed*: as in ``Agent.run_task``."""
    response = agent.run_task(task) if typed is None else agent.run_task(task, typed=typed)
    denied = tuple(agent.denied_unconfirmed)
    success = agent.last_run_ok
    warn_unfinished_background(agent)
    stop_unfinished_background(agent)
    return TaskResult(success=success, response=response, turns=agent.turns,
                      total_tokens=agent.total_tokens, denied=denied, end=end_of(agent))


def finish_agent(agent: Agent) -> Optional[Path]:
    """Close the agent: surface sensitive edits, close the browser it opened (its
    throwaway profile goes with it), then finalise the session. Returns the
    transcript path when the mode writes one."""
    warn_sensitive_changes(agent)
    try:
        from .tools.browser import close_for_owner
        close_for_owner(getattr(agent, "job_owner", ""))
    except Exception as e:                                     # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("the coder's browser could not be closed, so its profile folder may stay: %s", e)
    return agent.close()


def run_task_with_timeout(agent: Agent, task: str, timeout: Optional[float],
                          *, on_finished=None,
                          requested_timeout: Optional[float] = None,
                          cancel: Optional[threading.Event] = None,
                          tick: Optional[Callable[[float], None]] = None,
                          tick_s: float = 60.0) -> TaskResult:
    """Run one task another program gave on a worker thread, then close the agent there.

    ``timeout`` is the seconds the caller waits for the run, or None to wait
    however long it takes. ``requested_timeout``, when given, is the budget the
    timeout messages name (a caller that spent part of its budget before this
    call passes the remainder as ``timeout``).

    ``cancel``, when given, is an event the caller sets to give the run up; it
    is checked every ``_CANCEL_POLL_S`` seconds. ``tick``, when given, is called
    with the seconds waited so far every ``tick_s`` seconds while the run goes
    on (a heartbeat for the caller's own client); it must not raise.

    ``on_finished`` runs on the worker thread once the agent is closed, whether
    or not the caller is still waiting. When ``timeout`` elapses or ``cancel``
    is set the run is CANCELLED (``Agent.cancel``): no further tool call runs,
    the tool call in flight is killed or refused, the generation in flight is
    aborted, and every child of the run is cancelled with it. If the worker has
    not closed within STOP_GRACE_SECONDS the run is reported as timed out (or
    cancelled) and left to wind down and close on its own; an error it raises
    after that is logged. The host is long-lived, so the close-time reflection
    runs on its own thread."""
    box: dict = {}
    agent.reflect_in_background = True
    # Nobody is asked about this run's background jobs.
    agent.job_questions = False

    def _work():
        try:
            box["result"] = run_single_task(agent, task, typed=())
        except BaseException as e:     # noqa: BLE001
            box["error"] = e
        finally:
            box["job_lines"] = end_background_jobs(agent)
            try:
                finish_agent(agent)
            except Exception as e:     # noqa: BLE001
                box["close_error"] = e
            if getattr(agent, "transcript_error", None):
                box["transcript_error"] = getattr(agent, "transcript_error", None)
            if on_finished is not None:
                on_finished()
            if box.get("cancelled"):
                _report_late_failure(box)

    worker = threading.Thread(target=_work, name="coder-task", daemon=True)
    try:
        worker.start()
    except BaseException:
        try:
            finish_agent(agent)
        finally:
            if on_finished is not None:
                on_finished()
        raise
    given_up = _wait_for_worker(worker, timeout, cancel, tick, tick_s)
    if given_up is None:
        if "error" in box:
            if "transcript_error" in box and isinstance(box["error"], Exception):
                raise RuntimeError(f"{box['error']}\n\n[transcript] not written: "
                                   f"{box['transcript_error']}") from box["error"]
            raise box["error"]
        if "close_error" in box:
            raise box["close_error"]
        return _with_transcript_error(_with_job_lines(box["result"], box.get("job_lines")),
                                      box.get("transcript_error"))
    if given_up == "timeout":
        shown = timeout if requested_timeout is None else requested_timeout
        reason = f"timed out after {shown:g}s"
        note = f"coder task timed out after {shown:g}s and was cancelled"
    else:
        reason = "cancelled by the caller"
        note = "coder task cancelled by the caller"
    box["cancelled"] = note
    agent.cancel(reason)
    worker.join(STOP_GRACE_SECONDS)
    if worker.is_alive():
        response = (f"{note}: no further tool call will run; it is being "
                    "wound down")
    else:
        tails = []
        if "result" in box and box["result"].response:
            tails.append(box["result"].response)
        for key in ("error", "close_error"):
            if key in box:
                tails.append(f"{key} while winding down: {box[key]}")
        if "transcript_error" in box:
            tails.append(f"[transcript] not written: {box['transcript_error']}")
        response = "\n".join([note, *tails])
    return TaskResult(success=False, response=response, turns=agent.turns,
                      total_tokens=agent.total_tokens,
                      timed_out=given_up == "timeout",
                      denied=tuple(agent.denied_unconfirmed),
                      end=NOT_FINISHED if given_up == "timeout" else STOPPED)


# Seconds between two checks of a run's cancel event.
_CANCEL_POLL_S = 0.25


def _wait_for_worker(worker: threading.Thread, timeout: Optional[float],
                     cancel: Optional[threading.Event],
                     tick: Optional[Callable[[float], None]],
                     tick_s: float) -> Optional[str]:
    """Wait for *worker* to end. Returns None when it ended, "timeout" when
    *timeout* seconds (None: no limit) passed first, "cancelled" when *cancel*
    was set first. Calls *tick* every *tick_s* seconds while waiting."""
    started = time.monotonic()
    deadline = None if timeout is None else started + timeout
    next_tick = started + tick_s if tick is not None else None
    while True:
        now = time.monotonic()
        if not worker.is_alive():
            return None
        if cancel is not None and cancel.is_set():
            return "cancelled"
        if deadline is not None and now >= deadline:
            return "timeout"
        waits = [w for w in (
            None if deadline is None else deadline - now,
            None if next_tick is None else next_tick - now,
            None if cancel is None else _CANCEL_POLL_S) if w is not None]
        worker.join(max(0.0, min(waits)) if waits else None)
        if not worker.is_alive():
            return None
        if (tick is not None and next_tick is not None
                and time.monotonic() >= next_tick):
            tick(time.monotonic() - started)
            next_tick += tick_s


def _with_job_lines(result: TaskResult, lines) -> TaskResult:
    """*result* with one line per background job the run ended
    (:func:`end_background_jobs`) after its response."""
    if not lines:
        return result
    import dataclasses
    text = "\n".join(f"[background job] {line}" for line in lines)
    return dataclasses.replace(result, response=f"{result.response}\n\n{text}")


def _with_transcript_error(result: TaskResult, why) -> TaskResult:
    """*result* with a line after its response when the run's transcript could not
    be written (``Agent.transcript_error``)."""
    if not why:
        return result
    import dataclasses
    return dataclasses.replace(result, response=f"{result.response}\n\n[transcript] not written: {why}")


def _report_late_failure(box: dict) -> None:
    """Log a failure raised by a cancelled run while it wound down, so it is
    never silent even when the caller has already stopped listening."""
    from localm.debuglog import logger
    for key in ("error", "close_error"):
        if key in box:
            logger.warning("%s, then failed while winding down: %s: %s",
                           box["cancelled"], key, box[key])
            print_warning(f"cancelled coder task: {key}: {box[key]}")
