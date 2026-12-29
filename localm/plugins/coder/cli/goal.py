# SPDX-License-Identifier: AGPL-3.0-or-later
"""Goal mode: iterate the task until a verification command exits 0.

Success is judged by the command's exit code (an un-gameable oracle), not the
model, so it cannot declare premature success."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import localm.plugins.coder.cli as _cli
from ..agent import Agent
from ..demands import kept_note
from ..display import print_error, print_info, print_success, print_warning
from ..testcalls import RED, runs_tests, unknown_run
from ..testresults import SAID
from ..verify import (
    command_text,
    inconclusive_reason as _inconclusive_reason,
    is_inconclusive as _is_inconclusive,
    launch_failed as _launch_failed,
    run_verify as _run_verify,
    stopped as _stopped,
    stopped_feedback as _stopped_feedback,
    STOPPED,
    unproven as _unproven,
    verify_feedback as _goal_feedback,
)

# _run_verify and _goal_feedback live in ../verify.py (the agent loop runs the same
# check at its pre-done boundary in REPL/GUI sessions) and are re-bound here under
# their original names: the CLI package re-exports them, and _run_goal_loop below
# reads the name live so a patched `cli._run_verify` takes effect.
__all__ = ["_run_verify", "_goal_feedback", "_goal_task_wrap", "_run_goal_loop"]


def _goal_task_wrap(task: str, until_cmd: str) -> str:
    return (
        f"{task}\n\n"
        f"This task is verified by running `{command_text(until_cmd)}`, which must exit 0. "
        "Fix the underlying code until it passes. Do NOT modify the verification "
        "target itself (the tests or the check) to force a pass - that defeats the "
        "purpose. After you finish, the command is run for you and any failure is "
        "reported back for another attempt."
    )


def _run_goal_loop(agent: Agent, task: str, until_cmd: str, max_iters: int,
                   work_dir: Path, attachments: str = "",
                   interactive: bool = False) -> tuple[bool, str]:
    """Iterate: run the task, run the verify command, feed failures back, until it
    exits 0 or the iteration cap is hit. Returns (success, last_response).

    *interactive* (the REPL's /goal) runs each iteration as a terminal turn:
    tool calls are shown and a call that needs confirmation is asked.

    Success is judged solely by the command's exit code, so the model cannot
    declare a premature success; on exhaustion it reports failure honestly rather
    than papering over it. ``agent.goal_running`` names the command; the caller clears it."""
    # Live-attribute access so a test patching cli._run_verify is honoured (the
    # name moved into this submodule when cli.py became a package).
    from ..leftovers import of_run
    _run_verify = _cli._run_verify
    shown = command_text(until_cmd)
    agent.goal_running = until_cmd
    print_info(
        f"Goal mode: iterating on the task until `{shown}` exits 0 "
        f"(max {max_iters} iteration(s)).")
    agent._note_typed_request(task)
    mode: dict[str, Any] = {"interactive": True} if interactive else {}
    if attachments:
        response = agent.run_task(_goal_task_wrap(task, until_cmd),
                                  attachments=attachments, record_request=False, typed=[task], **mode)
    else:
        response = agent.run_task(_goal_task_wrap(task, until_cmd), record_request=False,
                                  typed=[task], **mode)
    told = False
    for attempt in range(1, max_iters + 1):
        said = agent._gone_asks
        try:
            with of_run(getattr(agent, "job_owner", None)):
                outcome = _run_verify(until_cmd, work_dir)
        finally:
            agent._look_at_list()
        if not interactive and (gone := agent._gone_asks - said):
            print_info(kept_note(gone), to_stderr=True)
        code, output = outcome
        did_not_start = _launch_failed(outcome)
        if code == 0:
            print_success(
                f"Goal met: `{shown}` exited 0 after {attempt} iteration(s).")
            response = agent.goal_met(response, shown)
            state, why = _unproven(until_cmd, code, output, work_dir)
            if state:
                print_warning(f"The goal command ended well, but {SAID[state]}: {why}.")
            return True, response
        if _is_inconclusive(until_cmd, code, did_not_start):
            # The check never ran (could not start, or collected nothing). No
            # code change can affect that, so iterating on it would burn the
            # whole budget asking the model to fix a condition it cannot reach.
            # Not success either: nothing was verified, and for a caller reading
            # the exit code that has to stay distinct from a green run.
            #
            # Narrow: a missing script or a missing dependency surfaces as an
            # ordinary non-zero exit, NOT as this branch, and keeps its retries -
            # the model has a shell and can create the script, chmod +x, or
            # install the dep.
            print_error(
                f"Goal NOT verified: `{shown}` "
                f"{_inconclusive_reason(until_cmd, code, did_not_start)} "
                f"(exit {code}) after {attempt} iteration(s). Nothing was "
                "actually checked, so this is reported as unverified rather "
                "than as a pass or as a code failure to fix.")
            return False, agent.goal_missed(
                response, f"{shown} {_inconclusive_reason(until_cmd, code, did_not_start)} (exit {code})",
                tests=False)
        if _stopped(outcome):
            if not told and attempt < max_iters:
                told, before = True, agent._work_done()
                print_warning(f"The goal command did not finish: {STOPPED}. Telling the agent "
                              "that this is no failure.")
                agent.goal_running = None
                response = agent.continue_task(_stopped_feedback(until_cmd, output), **mode)
                agent.goal_running = until_cmd
                if agent._work_done() != before:
                    continue
            print_error(f"Goal NOT verified: `{shown}` did not finish: {STOPPED}. It gave "
                        "no answer, so this is neither a pass nor a failure.")
            return False, agent.goal_missed(
                response, f"{shown} did not finish: {STOPPED}", tests=False)
        if attempt == max_iters:
            print_error(
                f"Goal NOT met: `{shown}` still failing (exit {code}) after "
                f"{max_iters} iteration(s). Reporting failure rather than a false "
                "success.")
            tests = runs_tests(shown) or unknown_run(shown, str(code), output) == RED
            return False, agent.goal_missed(
                response, f"{shown} (exit {code})" if tests else f"{shown} fails (exit {code})", tests)
        print_warning(
            f"Verification failed (exit {code}); fixing and retrying "
            f"({attempt}/{max_iters})...")
        agent.goal_failed(until_cmd, outcome)
        response = agent.continue_task(_goal_feedback(until_cmd, code, output), **mode)
    return False, response
