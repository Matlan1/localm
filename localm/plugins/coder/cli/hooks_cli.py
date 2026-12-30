# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command-line handling of the commands a project config declares (tool hooks
and MCP servers): the trust decision at startup and the ``/hooks`` REPL
command."""

from __future__ import annotations

from typing import Optional, Sequence

from localm.console import markup_safe

from .. import project_checks
from ..display import console, print_info, print_success, print_warning


def _noun(hooks) -> str:
    """What *hooks* declares: "Tool hooks", "MCP servers" or both, or "Project
    settings" when it declares neither."""
    if not hooks.has_commands():
        return "Project settings"
    if not hooks.has_mcp():
        return "Tool hooks"
    if not hooks.has_hooks():
        return "MCP servers"
    return "Tool hooks and MCP servers"


def _show_hooks(hooks, new_only: bool = False, links: bool = True) -> None:
    where = hooks.config_path if hooks.has_commands() else hooks.trust_path.parent
    noun = "Project settings" if new_only else _noun(hooks)
    console.print(f"[bold]{noun}[/bold] in {markup_safe(str(where))}:")
    lines = [] if new_only else [*hooks.describe(), *hooks.describe_mcp(),
                                 *hooks.describe_project(), *hooks.describe_own(False, links)]
    waiting = hooks.describe_own(True, links)
    for line in lines:
        console.print(f"  {markup_safe(line)}")
    if lines and waiting and not hooks.untrusted():
        console.print("  [dim]New here and not used until you trust it:[/dim]")
    for line in waiting:
        console.print(f"  {markup_safe(line)}")


def _remember(hooks, links: bool = True) -> bool:
    """Trust *hooks* and record it, with *links* the project's links to another computer too.
    Returns True when the record was written; on a failure the hooks stay trusted for this
    session and the failure is reported."""
    from ..hook_trust import TrustStoreUnreadable
    try:
        hooks.remember_trust(links)
    except (OSError, TrustStoreUnreadable) as e:
        hooks.trust_for_session(links)
        print_warning(f"{_noun(hooks)} are trusted for this session only: the trust "
                      f"record could not be saved ({e}).")
        return False
    return True


def _apply_project(agent) -> None:
    """Load the project's trust-gated files into *agent* now that they are
    trusted (Agent.apply_project_trust)."""
    apply = getattr(agent, "apply_project_trust", None)
    if apply is not None:
        apply()


def _start_mcp(agent, *, remembered: bool) -> None:
    """Start the MCP servers the session held back, now that they are trusted,
    and say how many tools they registered. When the trusted config is not the
    one the session took its MCP servers from (after /cd), say instead that
    they start in a later session if the trust was *remembered*, and that they
    do not start otherwise."""
    from ..hook_trust import config_key
    _apply_project(agent)
    hooks = getattr(agent, "_tool_hooks", None)
    if hooks is None or not hooks.has_mcp():
        return
    started_from = getattr(agent, "_mcp_config", None)
    if started_from is None or config_key(started_from) != config_key(hooks.config_path):
        if remembered:
            print_info("This session keeps the MCP servers of the folder it started "
                       "in; the ones in this project start in its next session.")
        else:
            print_info("This session keeps the MCP servers of the folder it started "
                       "in, so the ones in this project are not started; trust them "
                       "with \"a\" (always) or /hooks trust to start them in later sessions.")
        return
    if getattr(agent, "_mcp_deferred", None) is not hooks:
        return
    names = agent.start_deferred_mcp()
    if getattr(agent, "_mcp_deferred", None) is None:
        print_info(f"MCP servers started: {len(names)} tool(s) registered.")


def _checks_to_list(hooks, work_dir, typed_verify) -> list[str]:
    """The project's own checks without an answer yet, which the answer to the
    trust question covers too: only the linters when the person typed a test
    command or the project's config names one. Empty when they cannot be worked
    out."""
    from ..hook_trust import TrustStoreUnreadable, checks_answer
    from ..project_config import ProjectConfigUnreadable
    from ..verify import detect_verify_command
    named = bool(typed_verify) or any(
        line.startswith("verify = ") for line in hooks.describe_project())
    try:
        if checks_answer(work_dir) is not None:
            return []
        command = None if named else detect_verify_command(work_dir)
        checks = project_checks.folder_checks(work_dir, command, linters_only=named)
        return checks + project_checks.download_lines(work_dir) if checks else []
    except (OSError, TrustStoreUnreadable, ProjectConfigUnreadable) as e:
        print_warning(f"The project's own checks could not be listed: {e}")
        return []


def ask_trust(hooks, checks: Sequence[str] = ()) -> str:
    """Ask whether to run *hooks* and start its MCP servers, and with them the
    project's own *checks*. Returns "session", "always" or "no"; an interrupted
    prompt counts as "no". When the rest of the project is trusted or needs no trust, the
    question is about the own items alone."""
    rest = hooks.needs_trust() and not hooks.trusted
    _show_hooks(hooks, new_only=not rest, links=False)
    if checks:
        downloads = [line for line in checks if isinstance(line, project_checks.Download)]
        console.print("This project's own checks, run after tasks that change files: "
                      + markup_safe(", ".join(name for name in checks if name not in downloads)))
        for line in downloads:
            console.print(markup_safe(line))
    if not rest:
        console.print("These come from the project folder and are not used yet. "
                      + ("What you trusted before stays as it is. " if hooks.trusted else "")
                      + "Only trust a project you know.")
        refused = "none of them is used"
    elif not hooks.has_commands():
        console.print("These settings and files come from the project folder and "
                      "change what the agent does and what it may do without asking. "
                      "Only trust a project you know.")
        refused = "none of them is used"
    elif not hooks.has_mcp():
        console.print("These commands run on this computer around the agent's tool "
                      "calls. Only trust hooks you have read.")
        refused = "calls a pre_tool_use hook checks are then refused"
    else:
        console.print("These commands run on this computer: each MCP server is "
                      "started as a process whose tools the agent can call"
                      + (", and the hooks run around the agent's tool calls"
                         if hooks.has_hooks() else "")
                      + ". Only trust commands you have read.")
        refused = "no MCP server is started"
        if hooks.has_hooks():
            refused += "; calls a pre_tool_use hook checks are refused"
    if rest and hooks.has_commands() and (hooks.has_project_items() or hooks.describe_own(True, False)):
        refused += "; the project settings and files listed are not used"
    verb = "Run them?" if rest and hooks.has_commands() else "Use them?"
    try:
        answer = console.input(
            f"[yellow]{verb} \\[y] this session, \\[a] always (until they "
            f"change), \\[N] no ({refused}): [/yellow]").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return "no"
    if answer in ("a", "always"):
        return "always"
    if answer in ("y", "yes"):
        return "session"
    return "no"


def _declined_message(hooks) -> str:
    if not hooks.has_commands():
        return ("Project settings and files not trusted: none of them is used "
                "(/hooks trust to change that).")
    if not hooks.has_mcp():
        return ("Tool hooks not trusted: none of them run, and a tool call a "
                "pre_tool_use hook would check is refused (/hooks trust to "
                "change that).")
    if not hooks.has_hooks():
        return ("MCP servers not trusted: none of them is started (/hooks trust "
                "to change that).")
    return ("Tool hooks and MCP servers not trusted: no MCP server is started, none "
            "of the hooks run, and a tool call a pre_tool_use hook would check is "
            "refused (/hooks trust to change that).")


def settle_project_trust(work_dir, *, trust_flag: bool, can_prompt: bool,
                         list_checks: bool = False, typed_verify: Optional[str] = None,
                         ) -> Optional[tuple[bool, bool]]:
    """Settle the project's trust before the session's settings are resolved,
    so the answer covers its ``auto_approve``, ``verify``, ``model`` and
    ``mode`` and the files the agent reads at startup. Links to another computer
    are asked about first, by themselves, so that what they hold is part of the
    question that follows; ``trust_flag`` trusts them too.

    Nothing to do when nothing needs trust, it is already trusted, or the
    project config cannot be read (resolving the settings reports that).
    ``trust_flag`` trusts and records it; otherwise an interactive terminal is
    asked. A refusal is kept for this process, and resolve_hook_trust reports
    it once the session is built.

    With *list_checks* the question also lists the project's own checks that
    have no answer yet, and the answer covers them: returned as
    ``(run, keep)`` for project_checks.settle, else None. *typed_verify* is the
    check command the person gave."""
    hooks = _project_hooks(work_dir)
    if hooks is not None and hooks.links_unanswered():
        if trust_flag:
            if _remember(hooks):
                print_success(f"{_noun(hooks)} in {hooks.trust_path.parent} trusted.")
        elif can_prompt:
            ask_links_now(work_dir)
        hooks = _project_hooks(work_dir)
    if hooks is None:
        return None
    if trust_flag:
        refused = any(item.record is not None and not hooks.allowed(name)
                      for name, item in hooks.own.items())
        if (hooks.unanswered() or refused) and _remember(hooks):
            print_success(f"{_noun(hooks)} in {hooks.trust_path.parent} trusted.")
        return None
    if not can_prompt or not hooks.unanswered(links=False):
        return None
    checks = _checks_to_list(hooks, work_dir, typed_verify) if list_checks else []
    choice = ask_trust(hooks, checks)
    if choice == "always":
        if _remember(hooks, links=False):
            print_success(f"{_noun(hooks)} trusted and remembered until they change.")
    elif choice == "session":
        hooks.trust_for_session(links=False)
        print_info(f"{_noun(hooks)} trusted for this session.")
    else:
        hooks.refuse()
    return (choice != "no", choice == "always") if checks else None


def _project_hooks(work_dir):
    """The ToolHooks of *work_dir*, None also when its config cannot be read."""
    from ..hooks import ToolHooks
    from ..project_config import ProjectConfigUnreadable
    try:
        return ToolHooks.load(work_dir)
    except ProjectConfigUnreadable:
        return None


def ask_links_now(work_dir) -> None:
    """Ask at the terminal about the links of *work_dir* to another computer and record the
    answer; an interrupted question counts as no."""
    from ..display import ask_links
    from ..hook_trust import answer_links, links_question
    question = links_question(work_dir)
    if question is None:
        return
    if line := answer_links(work_dir, *(ask_links(question) or (False, False))):
        print_warning(line)


def settle_links(work_dir) -> None:
    """Settle the trust of the project at *work_dir* before any of it is read, when its
    links to another computer have no answer yet."""
    hooks = _project_hooks(work_dir)
    if hooks is not None and hooks.links_unanswered():
        settle_project_trust(work_dir, trust_flag=False, can_prompt=True)


def resolve_hook_trust(agent, *, trust_flag: bool, can_prompt: bool) -> None:
    """Settle, at startup, whether the session's project hooks may run and its
    MCP servers may start.

    Nothing to do when there are none or they are already trusted.
    ``trust_flag`` (``--trust-hooks``) trusts and records them. Otherwise an
    interactive terminal is asked; without one they stay untrusted and that is
    reported once. MCP servers held back start as soon as they are trusted."""
    hooks = getattr(agent, "_tool_hooks", None)
    if hooks is None or not hooks.unanswered():
        return
    if hooks.revoked and not trust_flag:
        if hooks.claim_untrusted_report():
            print_warning(_declined_message(hooks))
        return
    if trust_flag:
        remembered = _remember(hooks)
        if remembered:
            print_success(f"{_noun(hooks)} in {hooks.config_path} trusted.")
        _start_mcp(agent, remembered=remembered)
        return
    if not can_prompt:
        if hooks.needs_trust() and not hooks.trusted and hooks.claim_untrusted_report():
            print_warning(hooks.untrusted_message(), to_stderr=True)
        return
    if not hooks.unanswered(links=False):
        return
    checks = []
    if agent.checks_asker is not None and project_checks.stand(agent, "tests")[0] == "open":
        checks = _checks_to_list(hooks, agent.cwd, agent.typed_verify)
    choice = ask_trust(hooks, checks)
    if checks:
        project_checks.settle(agent, choice != "no", choice == "always")
    if choice == "always":
        remembered = _remember(hooks, links=False)
        if remembered:
            print_success(f"{_noun(hooks)} trusted and remembered until they change.")
        _start_mcp(agent, remembered=remembered)
    elif choice == "session":
        hooks.trust_for_session(links=False)
        print_info(f"{_noun(hooks)} trusted for this session.")
        _start_mcp(agent, remembered=False)
    else:
        if hooks.needs_trust() and not hooks.trusted:
            hooks.revoke()
            hooks.claim_untrusted_report()
            print_warning(_declined_message(hooks))


def _forget_links(agent) -> bool:
    """Forget what was answered about files of the session's project on another computer."""
    from ..hook_trust import forget_links
    return forget_links(agent.cwd)


def handle_hooks_command(arg: str, agent) -> None:
    """``/hooks`` shows the project's hooks and MCP servers and whether they
    are trusted; ``/hooks trust`` trusts and remembers them, but not links to
    another computer, and starts MCP servers the session held back; ``/hooks forget`` drops the remembered trust
    and stops the hooks for this session (MCP servers it already started keep
    running until it ends)."""
    from ..hook_trust import left_out_line
    hooks = getattr(agent, "_tool_hooks", None)
    if hooks is None or not (hooks.needs_trust() or hooks.own):
        if arg.strip().lower() == "forget" and _forget_links(agent):
            print_info("This project is no longer trusted: its settings and files are not used.")
            return
        if getattr(agent, "restricted", False):
            print_info("Tool hooks never run and MCP servers never start in a "
                       "restricted session.")
        else:
            print_info("No tool hooks or MCP servers are configured for this "
                       "project ([[hooks.pre_tool_use]] / [[hooks.post_tool_use]] "
                       "/ [mcp.servers.<name>] in .localcoder/config.toml).")
        return
    sub = arg.strip().lower()
    if sub == "trust":
        remembered = _remember(hooks, links=False)
        if remembered:
            print_success(f"{_noun(hooks)} trusted and remembered until they change.")
        if line := left_out_line(agent.cwd):
            print_info(line)
        _start_mcp(agent, remembered=remembered)
        return
    if sub == "forget":
        from ..hook_trust import TrustStoreUnreadable, forget_trust
        hooks.revoke()
        try:
            forget_trust(hooks.trust_path)
            _forget_links(agent)
        except (OSError, TrustStoreUnreadable) as e:
            print_warning(f"Could not update the trust record ({e}); the hooks "
                          "are stopped for this session only.")
            return
        if not hooks.has_commands():
            print_info("This project is no longer trusted: its settings and files are not used.")
        elif not hooks.has_mcp():
            print_info("Tool hooks are no longer trusted: none of them run, and a tool "
                       "call a pre_tool_use hook would check is refused.")
        else:
            detail = ""
            if hooks.has_hooks():
                detail = (", none of the hooks run, and a tool call a pre_tool_use "
                          "hook would check is refused")
            print_info(f"{_noun(hooks)} are no longer trusted: later sessions start "
                       f"no MCP server{detail}. MCP servers this session already "
                       "started keep running until it ends.")
        return
    if sub:
        print_info("Usage: /hooks [trust | forget]")
        return
    _show_hooks(hooks)
    if not hooks.has_commands():
        state = ("trusted: they are used" if not hooks.untrusted() else
                 "NOT trusted: none of them is used")
    elif not hooks.has_mcp():
        state = ("trusted: they run" if hooks.trusted else
                 "NOT trusted: none run, and calls a pre_tool_use hook checks are refused")
    else:
        state = ("trusted: MCP servers start and hooks run" if hooks.trusted else
                 "NOT trusted: no MCP server starts and no hook runs")
    console.print(f"  [dim]{state}. /hooks trust or /hooks forget to change it.[/dim]")
    if left_out_line(agent.cwd):
        console.print("  [dim]/hooks forget asks about the links again.[/dim]")
