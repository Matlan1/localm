# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tools that talk to the user or switch plan mode: ask_user, enter_plan_mode,
exit_plan_mode.

Each receives the hidden ``_session`` (the calling Agent) and ``_interactive``
(whether that agent owns a terminal) arguments from ``_execute_tool``. A
terminal session asks on the terminal. A session with a ``confirm_handler`` and
no terminal (the GUI) gets plan approval through that handler as an
approve/reject card; it cannot carry a typed answer, so ask_user is unavailable
there. A run with neither returns an error telling the model to decide.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .base import DECLINED, NOT_RUN, NOTHING, ToolResult, because

MAX_QUESTION = 2000
MAX_OPTIONS = 9
MAX_OPTION = 200
MAX_ANSWER = 4000
MAX_PLAN = 20000

_APPROVE = ("y", "yes", "approve", "ok")
_AUTORUN = ("a", "auto", "autorun", "auto-run")
_REJECT = ("n", "no")


def _channel(session: Any, interactive: bool) -> str:
    """"terminal", "handler" or "none": how *session* can reach the user."""
    if interactive:
        return "terminal"
    if getattr(session, "confirm_handler", None) is not None:
        return "handler"
    return "none"


def _top_level_only(session: Any, tool: str) -> Optional[ToolResult]:
    """An error for a sub-agent calling *tool*, else None."""
    if session is None:
        return ToolResult.error(f"{tool} is not available here: no session.")
    if getattr(session, "parent", None) is not None:
        return ToolResult.error(
            f"{tool} is not available to a sub-agent. Decide yourself, state "
            "the assumption in your final answer, and let the parent agent "
            "take it to the user.")
    return None


def _read_answer(prompt: Any, session: Any = None, answers: str = "") -> Optional[str]:
    """One line from the terminal, or None when the prompt ended without an
    answer: end of input, Ctrl-C, or an exit command, any of which stops
    *session*'s run (nobody is there to ask). Any other /command is refused and
    the prompt asks again."""
    from .. import display as _display
    while True:
        try:
            raw = _display.console.input(prompt)
        except (EOFError, KeyboardInterrupt):
            _stop_run(session, _display.PROMPT_NO_ANSWER)
            return None
        if not raw.strip().startswith("/"):
            return raw
        if _display._command_at_prompt(raw.strip(), answers):
            _stop_run(session, _display.consume_prompt_ended())
            return None


def _ended_result(tool: str, session: Any, tail: str = "") -> ToolResult:
    """The error for *tool* whose prompt ended without an answer: the model
    reads why the run is stopping, the audit summary names who stopped it."""
    from ..agent.execution import prompt_end_audit_summary, prompt_end_phrase
    ended = getattr(session, "_stop_reason", "") or ""
    result = ToolResult.error(
        f"{tool} got no answer: {prompt_end_phrase(ended)}, so the run is "
        f"stopping.{tail}")
    result.summary = f"ERROR: {tool} {prompt_end_audit_summary(ended)}"
    return result


def _stop_run(session: Any, reason: str) -> None:
    """Stop *session*'s run because a prompt ended without an answer."""
    from .. import display as _display
    stop = getattr(session, "_stop_for_prompt_end", None)
    if callable(stop):
        stop(reason)
        _display.print_warning(f"[stopped: {reason}]")


def _options(options: Any) -> list[str]:
    """The short answers that ask_user offers for its argument *options*."""
    if isinstance(options, str):
        options = options.splitlines()
    said = [" ".join(str(o).split())[:MAX_OPTION] for o in options or () if isinstance(o, (str, int, float))]
    return [o for o in said if o]


def _refused(options: Any) -> str:
    """Why ask_user does not ask with its argument *options*, "" when it does."""
    if options is not None and not isinstance(options, str) and (not isinstance(options, list) or not all(
            isinstance(o, (str, int, float)) for o in options)):
        return "ask_user 'options' must be a list of short answer strings."
    return "" if (n := len(_options(options))) <= MAX_OPTIONS else f"ask_user takes at most {MAX_OPTIONS} options, got {n}."


def question_of(call: Any) -> str:
    """The question of the ask_user *call* with its numbered options, "" for any other call
    and for one that is refused for its options (:func:`_refused`)."""
    question = call.args.get("question") if call.name == "ask_user" else None
    options = call.args.get("options")
    return "" if _refused(options) else "\n".join([question.strip()[:MAX_QUESTION], *(f"{i}. {o}" for i, o in enumerate(
        _options(options if isinstance(options, (str, list)) else None), 1))]) if isinstance(question, str) else ""


def tool_ask_user(cwd: Path, question=None, options=None,
                  _session: Any = None, _interactive: bool = False) -> ToolResult:
    """Ask the user *question*, optionally offering numbered *options*, and
    return the answer."""
    blocked = _top_level_only(_session, "ask_user")
    if blocked is not None:
        return blocked
    if not isinstance(question, str) or not question.strip():
        return ToolResult.error(
            "ask_user needs a non-empty 'question' string.")
    question = question.strip()[:MAX_QUESTION]
    if refused := _refused(options):
        return ToolResult.error(refused)
    opts = _options(options)

    channel = _channel(_session, _interactive)
    if channel == "handler":
        return ToolResult.error(
            "ask_user is not available in this session: it has no way to "
            "collect a typed answer. Decide yourself, state the assumption, "
            "or ask the question in your reply and stop.")
    if channel == "none":
        return ToolResult.error(
            "ask_user is not available: this run is unattended and nobody can "
            "answer. Decide yourself and state the assumption in your final "
            "answer.")

    from .. import display as _display
    console = _display.console
    console.print()
    console.print(_display.Panel(
        _display._sanitized_text(_display.visible(question)), title="Question from the agent",
        border_style="cyan", expand=False))
    for i, opt in enumerate(opts, 1):
        console.print(f"  [bold]{i}[/bold]. {_display.safe_markup(_display.visible(opt))}")
    hint = "number or your own answer" if opts else "your answer"
    raw = _read_answer(_display._sanitized_text(f"  Answer ({hint}): ",
                                                style="cyan"), _session,
                       "your answer" if not opts else "a number or your own answer")
    if raw is None:
        return _ended_result("ask_user", _session)
    answer = raw.strip()[:MAX_ANSWER]
    if not answer:
        return ToolResult.success(
            "The user gave no answer. Decide yourself and state the "
            "assumption.", summary="no answer", outcome=NOTHING, why=because("no_answer"))
    picked = bool(opts) and answer.isdecimal() and 1 <= int(answer) <= len(opts)
    number, answer = answer, opts[int(answer) - 1] if picked else answer
    _session.note_answer(f"{int(number)}. {answer}" if picked else answer)
    return ToolResult.success(f"The user answered: {answer}",
                              summary=f"answer: {answer[:60]}")


def tool_enter_plan_mode(cwd: Path, reason=None,
                         _session: Any = None, _interactive: bool = False) -> ToolResult:
    """Switch plan mode on."""
    blocked = _top_level_only(_session, "enter_plan_mode")
    if blocked is not None:
        return blocked
    if _channel(_session, _interactive) == "none":
        return ToolResult.error(
            "enter_plan_mode is not available: this run is unattended, so "
            "nobody could approve a plan. Carry on with the task.")
    if _session.plan_mode:
        return ToolResult.success(
            "Plan mode is already on. Investigate with read-only tools, then "
            "call exit_plan_mode with your plan.", summary="already in plan mode")
    _session.set_plan_mode(True)
    if _interactive:
        from .. import display as _display
        _display.print_info("  Plan mode on: the agent can only read until you "
                            "approve its plan (/plan off to leave).")
    from ..agent.planmode import plan_mode_note
    return ToolResult.success(
        plan_mode_note("ask_user" not in getattr(_session, "disabled_tools", frozenset())),
        summary="plan mode on")


def _approve_on_terminal(plan: str, session: Any = None) -> tuple[str, str]:
    """Show *plan* and ask for a verdict. Returns (verdict, feedback) with
    verdict "approve", "autorun", "revise", or "none" when the prompt ended
    without an answer and the run is stopping."""
    from .. import display as _display
    console = _display.console
    console.print()
    console.print(_display.Panel(
        _display.Markdown(_display.visible(plan)), title="Proposed plan",
        border_style="cyan"))
    console.print(
        "  [bold]y[/bold] approve   "
        "[bold]a[/bold] approve and auto-run until verified   "
        "[bold]n[/bold] or type what to change: revise")
    raw = _read_answer(_display._sanitized_text("  Plan? [y/a/n or feedback]: ",
                                                style="yellow"), session,
                       "y, a, n or your feedback")
    if raw is None:
        return "none", ""
    answer = raw.strip()
    low = answer.lower()
    if low in _APPROVE:
        return "approve", ""
    if low in _AUTORUN:
        return "autorun", ""
    if low in _REJECT:
        return "revise", ""
    for prefix in ("n:", "no:", "n -", "no -"):
        if low.startswith(prefix):
            return "revise", answer[len(prefix):].strip()[:MAX_ANSWER]
    return "revise", answer[:MAX_ANSWER]


def tool_exit_plan_mode(cwd: Path, plan=None,
                        _session: Any = None, _interactive: bool = False) -> ToolResult:
    """Present *plan* for approval; leave plan mode when it is approved."""
    blocked = _top_level_only(_session, "exit_plan_mode")
    if blocked is not None:
        return blocked
    if not _session.plan_mode:
        return ToolResult.error(
            "exit_plan_mode is only for plan mode, which is off. Carry on "
            "with the task.")
    if not isinstance(plan, str) or not plan.strip():
        return ToolResult.error(
            "exit_plan_mode needs the whole plan as a non-empty markdown "
            "'plan' string.")
    plan = plan.strip()
    if len(plan) > MAX_PLAN:
        return ToolResult.error(
            f"The plan is {len(plan)} characters; keep it under {MAX_PLAN} "
            "and call exit_plan_mode again.")

    channel = _channel(_session, _interactive)
    if channel == "terminal":
        verdict, feedback = _approve_on_terminal(plan, _session)
        if verdict == "none":
            return _ended_result("exit_plan_mode", _session,
                                 " Plan mode stays on.")
    elif channel == "handler":
        from ..confirm import invoke_confirm
        from ..parser import ToolCall
        call = ToolCall(name="exit_plan_mode", args={"plan": plan},
                        raw="", start=0, end=0)
        approved = invoke_confirm(_session.confirm_handler, call, agent=None,
                                  asker=_session)
        from ..confirm import consume_plan_verdict, consume_unanswered
        detail = consume_plan_verdict()
        if not approved and consume_unanswered():
            return ToolResult.success(
                "Nobody answered the plan approval before it timed out; the "
                "user did not reject it. Plan mode stays on. Give the plan in "
                "your reply, or call exit_plan_mode again later.",
                outcome=NOT_RUN, why=because("no_answer"),
                summary="plan approval timed out")
        if approved:
            verdict, feedback = "approve", ""
            if detail is not None and detail[0] == "autorun":
                verdict = "autorun"
        else:
            verdict, feedback = "revise", ""
            if detail is not None and detail[0] == "revise":
                feedback = detail[1][:MAX_ANSWER]
    else:
        return ToolResult.error(
            "exit_plan_mode cannot get an approval: this run is unattended. "
            "Plan mode stays on; give the plan as your final answer.")

    if verdict == "revise":
        if feedback:
            _session.note_answer(feedback)
        why = (f" The user's feedback: {feedback}" if feedback
               else " The user gave no reason; ask in your reply what to "
                    "change, or revise the plan.")
        return ToolResult.success(
            "The user did not approve the plan. Plan mode stays on." + why +
            " Revise the plan (investigate more if needed) and call "
            "exit_plan_mode again.", summary="plan not approved", outcome=DECLINED,
            why=because("declined"))

    _session.set_plan_mode(False)
    if verdict == "autorun":
        cmd = _session._begin_plan_autorun()
        label = ""
        if cmd is not None:
            from ..verify import command_text
            label = command_text(cmd)
            text = (
                "The user approved the plan and switched on auto-run. Plan "
                "mode is off. Carry the plan out now: tool calls run without "
                "asking for the rest of this task (the shell safety gate and "
                f"tools set to always confirm still ask), and `{label}` must "
                "exit 0 before the task finishes.")
        else:
            text = (
                "The user approved the plan and switched on auto-run. Plan "
                "mode is off. Carry the plan out now: tool calls run without "
                "asking for the rest of this task (the shell safety gate and "
                "tools set to always confirm still ask). No verification command was "
                "found for this project, so run the tests yourself before "
                "finishing.")
        if _interactive:
            from .. import display as _display
            _display.print_info(
                "  Plan approved, auto-run on for this task"
                + (f" (until `{_display.safe_markup(label)}` passes)."
                   if cmd is not None else " (no verification check found)."))
        return ToolResult.success(text, summary="plan approved, auto-run")
    if _interactive:
        from .. import display as _display
        _display.print_info("  Plan approved; plan mode off.")
    return ToolResult.success(
        "The user approved the plan. Plan mode is off. Carry the plan out "
        "now, step by step.", summary="plan approved")
