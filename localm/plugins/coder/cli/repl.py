# SPDX-License-Identifier: AGPL-3.0-or-later
"""The interactive REPL: multiline input, readline/tab-completion setup, the read
loop, and the /command handler."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Optional, cast

import click

from localm import card_fit
from localm.audit import mode_at_least_as_private

from .. import model_catalog
from ..agent import Agent
from ..agent.checkpoint import STATE_FINISHED, checkpoint_state, describe_saved_session
from ..agent.persistence import drop_created_and_deleted
from ..audit import SessionMode
from ..backends.http import CoderAuthError
from ..display import (
    confirm,
    console,
    print_error,
    print_help,
    print_info,
    print_success,
    print_warning,
    safe_markup,
)
from .. import project_checks
from ..review_guard import classify_sensitive_changes, render_warning
from ..tools.git import ensure_private_state_ignored
from .goal import _run_goal_loop
from .kept_cli import say_kept_asks

_AT_MENTION_RE = re.compile(
    r"(?:^|(?<=\s))@([A-Za-z0-9_./\\-]+(?::\d+(?:-\d+)?)?)(?=\s|$|[.,;!?])"
)


def _stdin_has_buffered_data() -> bool:
    """Return True when interactive stdin already has buffered pasted bytes waiting."""
    try:
        if not getattr(sys.stdin, "isatty", lambda: False)():
            return False
        if os.name == "nt":
            import msvcrt
            return bool(msvcrt.kbhit())
        import select
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        return bool(ready)
    except Exception:
        return False


def _read_multiline() -> str:
    """
    Read one user message, supporting backslash line continuation and
    coalescing multi-line terminal pastes into a single message.
    """
    typed, pasted = _read_input()
    return "\n".join([typed, *pasted])


def _read_input() -> tuple[str, list[str]]:
    """Read one message as (typed text, pasted lines that followed it).

    The typed part is what the prompt returned, with backslash continuations
    joined. Pasted lines arrive in the same read and are kept apart so a
    /command is never built from them."""
    lines: list[str] = []
    extra_lines: list[str] = []
    first = True
    card_fit.say_found()
    while True:
        prompt = "\n[bold green]You[/bold green]: " if first else "[dim]...[/dim] "
        try:
            line = console.input(prompt)
        except (KeyboardInterrupt, EOFError):
            raise
        if line.endswith("\\"):
            lines.append(line[:-1])
            first = False
        else:
            lines.append(line)
            extra_lines = _drain_pasted_lines()
            if len(extra_lines) >= 2:
                print_info(f"  (pasted {len(extra_lines) + 1} lines)")
            break
    return "\n".join(lines), extra_lines


def _drain_with_readline() -> list[str]:
    """Pasted lines still waiting in the console input buffer (Windows)."""
    lines = []
    while _stdin_has_buffered_data():
        extra = sys.stdin.readline()
        if not extra:
            break
        lines.append(extra.rstrip("\r\n"))
    return lines


def _drain_fd() -> list[str]:
    """Pasted lines still waiting on the terminal (POSIX), read straight from
    the file descriptor: one read can return several pasted lines, and a
    buffered readline would keep the rest where select() cannot see them.
    See test_paste_into_a_real_pty_arrives_as_one_message."""
    try:
        if not sys.stdin.isatty():
            return []
        import select
        fd = sys.stdin.fileno()
        chunks: list[bytes] = []
        while select.select([fd], [], [], 0.05 if chunks else 0.0)[0]:
            data = os.read(fd, 65536)
            if not data:
                break
            chunks.append(data)
    except (OSError, ValueError):
        return []
    text = b"".join(chunks).decode(sys.stdin.encoding or "utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").splitlines()


def _drain_pasted_lines() -> list[str]:
    """Lines of a paste that arrived after the first one, read without waiting
    for more typing."""
    return _drain_with_readline() if os.name == "nt" else _drain_fd()


def _at_attachments(user_input: str, cwd: Path, scope_allows=None) -> str:
    """Attach existing workspace files referenced as @path or @path:start-end.

    Each file is read through the read_file tool, so confinement, notebook
    rendering and size truncation match what the model would see from its own
    read. A path outside *scope_allows* (the session's /scope) is not attached.
    Tokens that name no file (a decorator, an @handle) are left alone."""
    if "@" not in user_input:
        return ""
    from ..tools.files import tool_read_file

    attachments: list[str] = []
    seen: set[str] = set()
    for match in _AT_MENTION_RE.finditer(user_input):
        spec = match.group(1).rstrip(".")
        if not spec or spec in seen:
            continue
        seen.add(spec)
        path_part, offset, limit = spec, 0, 0
        if ":" in spec:
            base, rng = spec.rsplit(":", 1)
            m = re.fullmatch(r"(\d+)(?:-(\d+))?", rng)
            if m:
                path_part = base
                offset = max(1, int(m.group(1)))
                end_ln = max(offset, int(m.group(2))) if m.group(2) else offset
                limit = end_ln - offset + 1
        candidate = cwd / path_part
        try:
            if not candidate.is_file():
                continue
        except OSError:
            continue
        if scope_allows is not None and not scope_allows(path_part):
            print_info(f"  @{path_part} is outside this session's scope - not attached")
            continue
        result = tool_read_file(cwd, path_part, offset, limit)
        if not result.ok:
            print_info(f"  @{spec} not attached: {result.output}")
            continue
        trunc_note = " (truncated)" if result.truncated else ""
        print_info(f"  Attached {result.summary}{trunc_note}")
        attachments.append(
            f'<attached_file path="{spec}">\n{result.output}\n</attached_file>')

    if not attachments:
        return ""
    return "\n\n" + "\n\n".join(attachments)


def _expand_at_mentions(user_input: str, cwd: Path, scope_allows=None) -> str:
    """*user_input* with its @file attachments appended."""
    return user_input + _at_attachments(user_input, cwd, scope_allows)


# Every REPL slash command, for tab completion and /help
_SLASH_COMMANDS = (
    "/help", "/exit", "/quit", "/clear", "/model", "/mode", "/cwd", "/cd",
    "/reindex", "/verbose", "/approve", "/history", "/undo", "/resume",
    "/sessions", "/compact", "/memory", "/remember", "/forget", "/save",
    "/export", "/scope", "/changes", "/diff", "/bg", "/verify", "/goal",
    "/review", "/doctor", "/hooks", "/plan", "/run-nothing",
)


def _setup_readline(agent: Agent) -> None:
    """
    Tab completion (slash commands + project paths) and persistent REPL
    history.

    Best-effort: stock Windows CPython has no readline (pyreadline3 provides
    it when installed), so every step degrades silently. History persists to
    .localcoder/repl_history only outside privacy mode - privacy promises no
    traces, and suppress_readline_history() has already disabled saving there.
    """
    try:
        import readline
    except ImportError:
        return

    def complete(text: str, state: int):
        buf = readline.get_line_buffer()
        if buf.startswith("/") and " " not in buf:
            options = [c + " " for c in _SLASH_COMMANDS if c.startswith(buf)]
        elif buf.startswith("/model "):
            try:
                if getattr(agent.backend, "provider_key_source", None) and \
                        agent.backend.provider_key_source() is not None:
                    models = list(getattr(agent, "_model_choices", []))
                else:
                    from localm.model_manager import load_registry
                    models = list(load_registry())
                options = [m for m in models if m.startswith(text)]
            except Exception:
                options = []
        else:
            # Complete the current token as a path relative to the project (with or without @ prefix)
            import glob as _g
            at_prefix = "@" if text.startswith("@") else ""
            lookup = text[1:] if at_prefix else text
            try:
                matches = _g.glob(str(agent.cwd / (lookup + "*")))
            except Exception:
                matches = []
            options = []
            for m in matches[:50]:
                rel = os.path.relpath(m, agent.cwd)
                suffix = os.sep if os.path.isdir(m) else ""
                options.append(at_prefix + rel + suffix)
        try:
            return options[state]
        except IndexError:
            return None

    try:
        readline.set_completer(complete)
        readline.set_completer_delims(" \t\n")
        readline.parse_and_bind("tab: complete")
    except Exception:
        return

    if agent.mode != SessionMode.PRIVACY:
        hist = agent.cwd / ".localcoder" / "repl_history"
        try:
            ensure_private_state_ignored(agent.cwd)
        except OSError as e:
            print_warning(f"Input history is not saved: could not keep it out of "
                          f"git ({e}).")
            return
        try:
            hist.parent.mkdir(parents=True, exist_ok=True)
            if hist.is_file():
                readline.read_history_file(str(hist))
            readline.set_history_length(500)
            import atexit

            def _save_history(path=str(hist)):
                if agent._private():
                    return
                try:
                    readline.write_history_file(path)
                except Exception:
                    pass

            atexit.register(_save_history)
        except Exception:
            pass


def _warn_goal_run_sensitive_changes(agent: Agent, before: dict) -> None:
    """Print review_guard's warning for the files this goal run touched:
    entries in agent.changed_files() whose write count exceeds *before*'s.
    Best-effort: never let this advisory break the REPL.

    See test_goal_run_warning_is_scoped_to_that_run_not_the_whole_session."""
    try:
        touched = [f for f in drop_created_and_deleted(agent.changed_files())
                   if f["writes"] > before.get(f["path"], 0)]
        message = render_warning(classify_sensitive_changes(touched))
        if message:
            print_warning(message)
    except Exception as e:                                  # noqa: BLE001
        from localm.debuglog import logger
        logger.debug("sensitive-changes warning skipped: %r", e)   # See test_classify_sensitive_changes_tolerates_malformed_entries.


def _asks_keep_fixing(agent: Agent) -> bool:
    """Ask, above the next input line, whether to go on until the tests of the last run
    pass. Returns whether it was asked: not with a goal of its own, not without a
    terminal, and not when the person has typed something already."""
    from localm.bugreport import stdin_is_interactive
    if (agent.goal_cmd is not None or not agent.may_keep_fixing()
            or not stdin_is_interactive() or _stdin_has_buffered_data()):
        return False
    names = [name for red in agent._run_end.tests()["red"] for name in red["tests"]]
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    said = f"Tests fail: {', '.join(names[:3])}{more}" if names else "The last test run did not finish"
    print_info(f"{said}. Keep fixing? [y/N]")
    return True


def _repl(agent: Agent) -> None:
    _setup_readline(agent)
    seen = agent._run_end
    while True:
        asked, seen = agent._run_end is not seen and _asks_keep_fixing(agent), agent._run_end
        try:
            typed, pasted = _read_input()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye.[/dim]")
            break

        user_input = typed.strip()
        if not user_input and not any(p.strip() for p in pasted):
            continue

        fixing = asked and not pasted and user_input.lower() in ("y", "yes")
        if asked and not pasted and user_input.lower() in ("n", "no"):
            continue

        if user_input.lower() in ("exit", "quit", "q", "bye"):
            console.print("[dim]Bye.[/dim]")
            break

        if user_input.startswith("/"):
            if pasted:
                print_info("  Lines pasted after a /command were not used.")
            stop = _handle_command(user_input, agent)
            if stop:
                break
            _ask_about_jobs(agent)
            continue

        if agent.goal_cmd is not None and agent.run_nothing and not agent.plan_mode:
            from ..agent.run_nothing import goal_refusal
            print_warning(goal_refusal(agent.goal_cmd))
            continue

        if agent.goal_cmd is not None and agent.goal_detected and not agent.plan_mode:
            refused = project_checks.goal_refusal(agent, agent.goal_cmd)
            if refused:
                print_warning(refused)
                if agent.quit_requested:
                    console.print("[dim]Bye.[/dim]")
                    break
                if agent.checks_unanswered:
                    continue
                agent.goal_cmd = None

        attachments = _at_attachments(
            user_input, agent.cwd,
            scope_allows=agent._scope_allows if agent.scope else None)
        user_input = "\n".join([typed, *pasted]).strip()
        kept = agent.kept_asks

        try:
            # The saved checkpoint is not cleared before the turn; the turn
            # itself clears or rewrites it. See
            # test_a_failed_turn_after_an_interrupted_one_keeps_the_saved_progress.
            if fixing:
                agent.keep_fixing(interactive=True)
            elif agent.goal_cmd is not None and not agent.plan_mode:
                before = {f["path"]: f["writes"] for f in agent.changed_files()}
                try:
                    if attachments:
                        _run_goal_loop(agent, user_input, agent.goal_cmd,
                                       agent.goal_max_iters, agent.cwd,
                                       attachments=attachments, interactive=True)
                    else:
                        _run_goal_loop(agent, user_input, agent.goal_cmd,
                                       agent.goal_max_iters, agent.cwd,
                                       interactive=True)
                finally:
                    agent.goal_running = None
                    _warn_goal_run_sensitive_changes(agent, before)
            else:
                if attachments:
                    agent.chat(user_input, attachments=attachments)
                else:
                    agent.chat(user_input)
        except KeyboardInterrupt:
            # _loop has already dealt with the checkpoint. The run's background
            # jobs that the user did not keep stop; kept ones run on.
            from .job_prompt import stop_on_interrupt
            stop_on_interrupt(agent)
        except CoderAuthError:
            # Must raise here to bypass generic Exception block and bubble up to main
            raise
        except Exception as e:
            print_error(f"Agent error: {e}")
            seen = None if fixing else seen
            import traceback
            if agent.verbose:
                traceback.print_exc()

        if getattr(agent, "quit_requested", False) is True:
            console.print("[dim]Bye.[/dim]")
            break

        _ask_about_jobs(agent)
        if agent.kept_asks - kept:
            say_kept_asks(agent)


def _ask_about_jobs(agent: Agent) -> None:
    """Ask about the background jobs that opened a port and the scheduled jobs that
    were set up since the last question, while the user is at the prompt."""
    from .job_prompt import ask_pending, ask_schedules
    ask_pending(agent)
    ask_schedules(agent)


def _project_path(agent: Agent, arg: str) -> Path:
    """*arg* as a path; a relative one is taken from the project directory."""
    path = Path(arg).expanduser()
    return path if path.is_absolute() else agent.cwd / path


def _print_model_list(provider, listed, current: str) -> None:
    """The numbered models of *listed*, *current* marked."""
    print_info(f"Models your {provider.label} key offers:")
    apart = False
    for number, entry in enumerate(listed.entries, 1):
        if entry.other and not apart:
            apart = True
            print_info("Other models, which may not be able to chat:")
        line = f"{number:>3}. {entry.id}"
        if entry.label != entry.id:
            line += f" ({entry.label})"
        if entry.deprecated:
            line += " deprecated"
        if entry.id == current:
            line += " current"
        print_info(line)


def _picked(backend, provider, answer: str, choices: list) -> str:
    """The model *answer* names: a number of *choices*, or a name the provider
    does not refuse. "" with a line saying why when it names none."""
    if answer.isdecimal():
        if not 1 <= int(answer) <= len(choices):
            print_warning(f"There is no model number {answer} in the list.")
            return ""
        return choices[int(answer) - 1]
    result = backend.provider_model_check(answer)
    if result.found is False:
        print_warning(model_catalog.unknown(
            provider.name, answer, backend.provider_models()))
        return ""
    if result.found is None:
        print_warning(f"{answer} was not checked: {result.problem}")
    return answer


def _remember_model(provider, model: str, private: bool) -> None:
    """Save *model* as the provider's remembered model; in a private session say
    that the pick is not saved."""
    if private:
        print_info("Privacy mode: the pick lasts for this session only.")
        return
    from localm.config import ConfigUnreadable
    from localm.config_write import set_global_config_key
    try:
        set_global_config_key(f"coder_{provider.name}_model", model, is_owner=True)
    except (ConfigUnreadable, OSError, TimeoutError, ValueError) as e:
        print_warning(f"The pick was not saved: {e}")


def ask_for_model(provider, backend, private: bool,
                  question: str = "Which model now (number or name, blank to stop)"
                  ) -> str:
    """List the models the key offers and ask *question* until the answer names
    one. Returns it, remembered unless *private*; "" for a blank answer, an
    interrupted one, or when there is no list, which is said."""
    listed = backend.provider_models()
    if listed.problem:
        print_warning(listed.problem)
    if listed.problem or not listed.entries:
        return ""
    _print_model_list(provider, listed, "")
    choices = [entry.id for entry in listed.entries]
    model = ""
    while not model:
        try:
            answer = click.prompt(
                question, default="", show_default=False).strip()
        except click.Abort:
            return ""
        if not answer:
            return ""
        model = _picked(backend, provider, answer, choices)
    print_info(f"Using {model}.")
    _remember_model(provider, model, private)
    return model


def _provider_model_command(agent: Agent, provider, arg: str) -> None:
    """``/model`` on a provider session. Without *arg*, print the numbered list
    of models the key offers; else switch to the number or name given, unless
    the provider does not have that name. Outside privacy mode the pick is saved
    as the provider's remembered model."""
    backend = agent.backend
    if not arg:
        listed = backend.provider_models()
        if listed.problem:
            print_warning(listed.problem)
            print_info(f"Model: {backend.model_id}")
            return
        agent._model_choices = [  # pyright: ignore[reportAttributeAccessIssue]
            entry.id for entry in listed.entries]
        _print_model_list(provider, listed, backend.model_id)
        print_info("Switch with /model <number or name>.")
        return
    new_model = _picked(backend, provider, arg,
                        getattr(agent, "_model_choices", []))
    if not new_model:
        return
    agent.set_model(new_model)
    print_success(f"Model switched to {new_model}.")
    _remember_model(provider, new_model,
                    mode_at_least_as_private(agent.mode, SessionMode.PRIVACY))


def _choose_tests(cwd, when: str, value: str) -> str:
    """Keep which tests run in the project in *cwd*, for ``/verify tests`` and ``/verify end``; the line to show."""
    from .. import which_tests
    place = {"tests": which_tests.WORKING, "end": which_tests.AT_END}[when]
    try:
        which_tests.choose(cwd, place, None if value == "default" else value)
    except (ValueError, OSError) as e:
        return f"Not changed: {e}" + (" or default" if isinstance(e, ValueError) else "")
    said = {which_tests.CHANGED: "those of the changed files", which_tests.ALL: "all", which_tests.NONE: "none"}
    now = which_tests.choice(cwd, place)
    return (f"Tests {'while the coder works' if when == 'tests' else 'at the end of a task'}: {said[now.value]} "
            f"({'set for this project' if now.own else 'from the settings'}).")


def _run_all_tests(agent: Agent) -> None:
    """``/verify run``: run all tests of the project once."""
    if agent.run_nothing:
        print_info('"run nothing" is on, so no test was started.')
    elif getattr(agent, "_run_state", None) is None:
        print_info("No task has run in this session yet.")
    else:
        agent.run_all_tests_now(interactive=True)


def _handle_command(raw: str, agent: Agent) -> bool:
    """Handle a /command. Returns True if the REPL should exit."""
    parts = raw[1:].split(" ", 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("exit", "quit", "q", "bye"):
        console.print("[dim]Bye.[/dim]")
        return True

    elif cmd == "help":
        print_help()

    elif cmd == "clear":
        agent.reset()
        print_info("Conversation cleared.")

    elif cmd == "model":
        source_of = getattr(agent.backend, "provider_key_source", None)
        found = cast("Optional[tuple]",
                     source_of() if callable(source_of) else None)
        if found is not None:
            _provider_model_command(agent, found[0], arg)
        elif not arg:
            print_info(f"Model: {agent.backend.model_id}")
        else:
            new_model = arg.strip()
            try:
                load_model = getattr(agent.backend, "load_model", None)
                unverified = not getattr(agent.backend, "can_load_models", True)
                if load_model is not None and not unverified:
                    print_info(f"Loading {new_model}...")
                    load_model(new_model)
                agent.set_model(new_model)
                if unverified:
                    print_warning(
                        f"Model set to {new_model}, but this backend cannot "
                        "confirm the name exists; a wrong name fails on the "
                        "next request.")
                else:
                    print_success(f"Model switched to {new_model}.")
            except Exception as e:
                print_error(f"Failed to switch model: {e}")

    elif cmd == "cwd":
        print_info(f"Working directory: {agent.cwd}")

    elif cmd == "cd":
        if not arg:
            print_info("Usage: /cd <path>")
        else:
            # Checked on the expanded string, before is_dir() or resolve()
            # touches the path.
            from localm.pathsafe import is_unc_or_device_path
            requested = agent.cwd / Path(arg).expanduser()
            new_dir = None
            if not (is_unc_or_device_path(arg)
                    or is_unc_or_device_path(str(requested))):
                new_dir = requested.resolve()
                if is_unc_or_device_path(str(new_dir)):
                    new_dir = None
            if new_dir is None:
                print_warning(
                    "/cd needs a local directory path, not a UNC or device path.")
            elif not new_dir.is_dir():
                print_warning(f"Not a directory: {new_dir}")
            else:
                # A project that marked itself private must not receive this
                # session's transcript, and the mode cannot be lowered to match
                # once the audit log is open - see the helper for the full story.
                # Shared with the web cwd route so the two surfaces agree.
                from ..privacy import refuse_move_into_stricter_project
                from .hooks_cli import settle_links
                # What the links of that folder lead to can pin its mode.
                settle_links(new_dir)
                refusal = refuse_move_into_stricter_project(
                    agent.mode.value, new_dir)
                if refusal:
                    print_warning(refusal)
                else:
                    had_goal, had_typed = agent.goal_cmd, agent.typed_verify
                    agent.set_cwd(new_dir)
                    print_info(f"Working directory: {new_dir}")
                    for note in agent.demand_notes:
                        print_info(note)
                    say_kept_asks(agent)
                    if had_goal is not None and agent.goal_cmd is None:
                        print_info("Goal mode off: the folder changed. Set it again with /goal.")
                    from .hooks_cli import resolve_hook_trust
                    resolve_hook_trust(agent, trust_flag=False, can_prompt=True)
                    if notes := agent.notes_news():
                        print_info(notes[2])
                    if agent.typed_verify is None:
                        project_checks.follow_folder(agent)
                    if agent.verify_cmd is not None:
                        print_info(project_checks.status_line(agent))
                    elif had_typed is not None:
                        print_info("No check in this folder. Set one with /verify <command>.")

    elif cmd == "verbose":
        agent.verbose = not agent.verbose
        print_info(f"Verbose: {'on' if agent.verbose else 'off'}")

    elif cmd == "approve":
        agent.auto_approve = not agent.auto_approve
        print_info(f"Auto-approve: {'on' if agent.auto_approve else 'off'}")

    elif cmd == "plan":
        if arg not in ("", "on", "off"):
            print_info("Usage: /plan, /plan on, /plan off")
        else:
            on = (not agent.plan_mode) if not arg else arg == "on"
            agent.set_plan_mode(on)
            if on:
                print_info(
                    "Plan mode on: the agent can only read and search until it "
                    "proposes a plan and you approve it. /plan off leaves it.")
            else:
                print_info("Plan mode off.")

    elif cmd == "run-nothing":
        if arg not in ("", "on", "off"):
            print_info("Usage: /run-nothing, /run-nothing on, /run-nothing off")
        else:
            agent.set_run_nothing((not agent.run_nothing) if not arg else arg == "on")
            if agent._checkpoint_path.is_file():
                agent.save_checkpoint()
            print_info("The coder reads and changes files, but starts no command and no test until /run-nothing off."
                       if agent.run_nothing else "The coder may run commands and tests again.")
            from ..jobs_run import running_commands
            if agent.run_nothing and (n := running_commands(agent)):
                print_info(f"{n} background command{'s are' if n > 1 else ' is'} still running. /bg lists and stops them.")

    elif cmd == "reindex":
        n = agent.reindex()
        print_info(f"Project map rebuilt - {n} files indexed.")

    elif cmd == "history":
        chars = agent.context_chars()
        ctx_tokens_est = chars // 4
        billed = agent.total_tokens
        billed_str = f"  ·  billed: ~{billed:,} tokens" if billed else ""
        console.print(
            f"[dim]Turns: {agent.turns}  ·  "
            f"Context: ~{ctx_tokens_est:,} tokens ({chars:,} chars){billed_str}  ·  "
            f"Map: {agent._project_map.file_count()} files[/dim]"
        )

    elif cmd == "sessions":
        from ..agent.checkpoint import list_checkpoints
        entries = list_checkpoints(agent.cwd)
        if not entries:
            print_info("No saved sessions for this project.")
        else:
            console.print(
                f"[dim]{len(entries)} saved session(s) for this project "
                "(newest first) - /resume <id> to continue one:[/dim]")
            for e in entries:
                changed = (f", {e['changed_files']} file(s) changed"
                          if e["changed_files"] else "")
                when = e["interrupted_at"] or "unknown time"
                console.print(
                    f"  [bold]{safe_markup(e['id'])}[/bold]  "
                    f"{safe_markup(e['title'])}  "
                    f"[dim]({e['state']}, {e['turns']} turns{changed}, "
                    f"{safe_markup(when)})[/dim]")

    elif cmd == "resume":
        # No id -> the most recent (the zero-argument default); an id from
        # /sessions resumes that SPECIFIC one, so several interrupted sessions
        # can coexist in one project.
        ckpt = agent.resume_session(arg or None)
        if ckpt is None:
            if arg:
                print_info(f"No saved session with id '{arg}'. Try /sessions "
                          "to list what is available.")
            else:
                print_info("No saved session found.")
        else:
            print_success(describe_saved_session(ckpt))
            if checkpoint_state(ckpt) != STATE_FINISHED:
                try:
                    agent.chat("Continue from where we left off.", record_request=False)
                except KeyboardInterrupt:
                    pass
                except Exception as e:
                    print_error(f"Agent error: {e}")

    elif cmd == "undo":
        msg = agent.undo()
        if msg is None:
            print_info("Nothing to undo.")
        else:
            print_success(msg)
            remaining = len(agent.undo_list())
            if remaining:
                print_info(f"({remaining} more step(s) on the undo stack)")

    else:
        return _handle_command_extended(cmd, arg, agent)

    return False


def _handle_command_extended(cmd: str, arg: str, agent: Agent) -> bool:
    """The second half of the /command dispatch: the changed-files / diff /
    compact / memory / save / export / scope commands and the unknown-command
    fallback. Always returns False (none of these exit the REPL), keeping a
    uniform signature with _handle_command."""
    if cmd == "changes":
        files = agent.changed_files()
        # Delegated work lives in another tree and is absent from
        # changed_files(); the footer is where it shows up ("" if none).
        from ..delegated import footer_for
        delegated = footer_for(agent)
        if not files:
            print_info("No files changed this session."
                       if not delegated else "No files changed in this tree.")
        else:
            for f in files:
                badge = ("captured (not written)" if f.get("captured")
                         else "new" if f["created"] else "edited")
                gone = "" if f["exists"] else "  [red](deleted since)[/red]"
                console.print(
                    f"  [cyan]{safe_markup(f['path'])}[/cyan]  [dim]{badge}, "
                    f"{f['writes']} write(s) via {safe_markup(f['last_tool'])}"
                    f"[/dim]{gone}"
                )
            print_info("Use /diff [path] for the cumulative changes.")
        if delegated:
            console.print(safe_markup(delegated))

    elif cmd == "diff":
        diff = agent.session_diff(arg or None)
        # Rendered separately from the diff document below, never appended into
        # it: Syntax(..., "diff") presents ONE applicable patch, and foreign hunks
        # inlined there would read as directly applicable when they are not.
        from ..delegated import footer_for
        delegated = footer_for(agent) if not arg else ""
        if not diff:
            print_info("No changes to show."
                       + (f" ('{arg}' was not changed this session)" if arg else ""))
        else:
            from rich.syntax import Syntax
            console.print(Syntax(diff, "diff", theme="monokai", line_numbers=False))
        if delegated:
            console.print(safe_markup(delegated))

    elif cmd == "bg":
        # "/bg", not "/jobs": an installed jobs plugin owns that noun for
        # SCHEDULED recurring jobs (localm job ..., the GUI Jobs tab,
        # /api/jobs), which are a disjoint list from this session's background
        # work.
        if arg:
            from .job_prompt import bg_action
            verb, _, job_id = arg.partition(" ")
            bg_action(agent, verb.lower(), job_id.strip())
            return False
        from ..background import get_registry
        from ..jobs_run import lifetime_text, run_jobs, runs
        registry = get_registry()
        rows = registry.list_status()
        host = getattr(agent, "job_host", None)
        if host is not None and getattr(host, "remote", False) \
                and host.holds(agent.job_owner):
            served, problem = run_jobs(agent)
            served = [r for r in served if r["_host"] is host]
            if problem:
                print_warning(f"The jobs on the localm server could not be read: "
                              f"{problem}")
            if served:
                console.print(f"[bold]On {safe_markup(host.where)}[/bold]")
            for r in served:
                urls = ", ".join(str(p.get("url")) for p in r.get("ports") or [])
                state = (lifetime_text(r, agent) if runs(r)
                         else str(r.get("state")))
                console.print(
                    f"  [cyan]{safe_markup(str(r.get('id')))}[/cyan]  shell  "
                    f"{safe_markup(str(r.get('label') or ''))}"
                    f"{'  ' + safe_markup(urls) if urls else ''}  "
                    f"[dim]{safe_markup(state)}[/dim]")
            if served and not rows:
                return False
        if not rows:
            print_info("No background work this session. Start some with "
                       "run_shell_background or spawn_agent_background.")
        else:
            running = [r for r in rows if runs(r)]
            done    = [r for r in rows if not runs(r)]
            if running:
                console.print("[bold]Running[/bold]")
                for r in running:
                    age = time.time() - r["started_at"]
                    kept = "  [green]kept[/green]" if r.get("disposition") == "keep" else ""
                    console.print(
                        f"  [cyan]{safe_markup(r['id'])}[/cyan]  "
                        f"{safe_markup(r['kind']):<6} "
                        f"{safe_markup(r['label'])}  [dim]{age:.0f}s[/dim]{kept}")
            if done:
                console.print("[bold]Finished[/bold]")
                for r in done:
                    res = r.get("result") or {}
                    extra = ""
                    if r["kind"] == "shell" and "exit_code" in res:
                        extra = f"exit {res['exit_code']}"
                    elif r["kind"] == "agent":
                        extra = f"{res.get('turns', 0)} turn(s)"
                        if res.get("branch"):
                            extra += f", branch {res['branch']}"
                    flag = "[red]" if r["state"] in ("failed", "killed") else "[dim]"
                    console.print(
                        f"  [cyan]{safe_markup(r['id'])}[/cyan]  "
                        f"{safe_markup(r['kind']):<6} "
                        f"{safe_markup(r['label'])}  {flag}"
                        f"{safe_markup(r['state'])}"
                        f"{extra and ' - ' + safe_markup(extra)}[/]")
        # The table is bounded, so a long session outgrows it. What fell off is
        # reported per KIND.
        dropped = dict(registry.dropped_undrained_by_kind)
        lost_agents = dropped.pop("agent", 0)
        if lost_agents:
            # Real loss: absorption is drain-only, so an evicted sub-agent
            # completion takes its summary, branch and diff with it.
            print_warning(
                f"{lost_agents} background sub-agent result(s) were discarded "
                "before they could be collected, and are lost.")
        other = sum(dropped.values())
        if other:
            # Not a silent loss: these are polled by id, and asking for an aged-out
            # one answers "No background job with id ...", listing the ids that do
            # exist. So this is housekeeping, reported as such.
            print_info(
                f"{other} older finished job(s) have aged out of the list "
                "(it is capped per kind). Check a job before it ages out.")

    elif cmd == "compact":
        ratio = agent._fill_ratio()
        did_compact = agent.compact()
        if did_compact:
            new_ratio = agent._fill_ratio()
            print_success(
                f"Compacted history. Context: {ratio:.0%} → {new_ratio:.0%} full."
            )
        else:
            print_info("Nothing to compact (too few turns).")

    elif cmd == "remember":
        if not arg:
            print_info("Usage: /remember <text>")
        else:
            try:
                from ..memory import is_remembered
                already = is_remembered(agent.cwd, arg)
                p = agent.remember(arg)
                if already:
                    print_info(f"Already in {p}; nothing changed.")
                else:
                    print_success(f"Remembered → {p}")
            except Exception as e:
                print_error(f"remember failed: {e}")

    elif cmd == "forget":
        if not arg:
            print_info("Usage: /forget <pattern>")
        else:
            try:
                p, n = agent.forget(arg)
            except OSError as e:
                print_error(f"forget failed: {e}")
                return False
            if p is None:
                print_info("No memory file found.")
            elif n == 0:
                print_info(f"No entries matching '{arg}'.")
            else:
                print_success(f"Removed {n} entr{'y' if n == 1 else 'ies'} from {p}.")

    elif cmd == "memory":
        mem = agent._memory
        if mem:
            console.print(f"[dim]{safe_markup(mem)}[/dim]")
        else:
            print_info("No memory file. Use /remember <text> to create one.")

    elif cmd == "mode":
        if not arg:
            # Show current mode
            m = agent.mode.value
            notes = {
                "privacy": (
                    "nothing saved automatically; on exit the lines that start localm's "
                    "coder are removed from the shell history files. An open bash or zsh "
                    "writes its own history when it closes, so the line of this session "
                    "goes with the next privacy session. cmd.exe keeps no history. "
                    "Online providers are explicit opt-in - warning shown if active."
                ),
                "log":     "JSONL audit trail → <data dir>/sessions/",
                "full":    "JSONL audit trail + markdown transcript on exit",
            }
            print_info(f"Session mode: {m}  - {notes.get(m, '')}")
        else:
            print_info(
                "Session mode cannot be changed mid-session "
                "(audit log is already open or closed). "
                "Start a new session with --mode <privacy|log|full>."
            )

    elif cmd == "save":
        filepath = _project_path(agent, arg or "conversation.json")
        if agent.mode == SessionMode.PRIVACY:
            console.print(
                "[yellow]⚠  Privacy mode is active. "
                "This will write the conversation to disk.[/yellow]"
            )
            if not confirm(f"  Save to {filepath}?"):
                print_info("Cancelled.")
                return False
        try:
            agent.save_history(filepath)
            print_success(f"Saved to {filepath}")
        except Exception as e:
            print_error(f"Save failed: {e}")

    elif cmd == "export":
        import time as _time

        if arg:
            out_path = _project_path(agent, arg)
        else:
            ts_label = _time.strftime("%Y-%m-%d_%H%M%S")
            out_path = agent.session_markdown_path(ts_label)

        if agent.mode == SessionMode.PRIVACY:
            console.print(
                "[yellow]⚠  Privacy mode is active. "
                "This will write the session transcript to disk.[/yellow]"
            )
            if not confirm(f"  Export session to {out_path}?"):
                print_info("Cancelled.")
                return False

        try:
            md_path = agent._write_session_markdown(out_path)
            print_success(f"Session exported → {md_path}")
        except Exception as e:
            print_error(f"Export failed: {e}")

    elif cmd == "doctor":
        from rich.text import Text
        from ..doctor import format_text, run_doctor
        print_info("Checking the model server, context, git, verify command "
                   "and MCP servers...")
        hooks = getattr(agent, "_tool_hooks", None)
        checks = run_doctor(
            agent.cwd, agent.backend, verify_cmd=agent.verify_cmd,
            verify_off=agent.verify_off and agent.verify_cmd is None,
            project_map=agent._project_map,
            language_context=getattr(agent, "language_context", None),
            trusted_mcp_servers=(hooks.mcp_servers
                                 if hooks is not None and hooks.trusted else None))
        console.print(Text(format_text(checks)), soft_wrap=True)

    elif cmd == "verify":
        from ..verify import command_text, detect_verify_command, no_check_reason
        if not arg:
            current = (command_text(agent.verify_cmd)
                       if agent.verify_cmd is not None else "(off)")
            if agent.verify_cmd is not None and project_checks.verify_declined(agent):
                current = f"{project_checks.check_name(agent.verify_cmd)} (not run: you said no)"
            said = project_checks.tests_said(agent)
            print_info(
                f"Verification: {current}\n" + (f"{said}\n" if said else "") +
                "  /verify <command>  check this instead\n"
                "  /verify auto       re-detect the project's check\n"
                "  /verify ask        be asked about this project's checks again\n"
                "  /verify off        no exit-code check\n"
                "  /verify run        run all tests now\n"
                "  /verify tests changed|all|default     which tests run while the coder works in this project\n"
                "  /verify end changed|all|none|default  which run at the end of a task in this project")
        elif agent.restricted:
            print_warning("A restricted session runs no checks.")
        elif arg == "ask":
            print_info(project_checks.ask_again(agent))
        elif arg == "run":
            _run_all_tests(agent)
        elif arg.split()[0] in ("tests", "end") and len(arg.split()) == 2:
            print_info(_choose_tests(agent.cwd, *arg.split()))
        elif arg == "off":
            agent.typed_verify = None
            agent.verify_cmd = None
            agent.verify_off = True
            print_info("Verification off - turns finish without an exit-code "
                       "check. The model's own 'done' is the only gate again.")
        elif arg == "auto":
            detected = detect_verify_command(agent.cwd, agent.language_context)
            agent.verify_cmd = detected
            agent.verify_off = False
            agent.typed_verify = None
            reason = None if detected else no_check_reason(agent.cwd, agent.language_context)
            if reason:
                print_warning("This project has a pytest setup but no check "
                              "can run. " + reason)
            elif detected is None:
                print_warning(
                    "No obvious check found in this project (looked for a "
                    "verify key in .localcoder/config.toml, Cargo.toml, go.mod, "
                    "a package.json test script, and a pytest setup). "
                    "Set one with /verify <command>.")
            else:
                print_info(project_checks.status_line(agent))
        else:
            agent.verify_cmd = agent.typed_verify = arg
            agent.verify_off = False
            print_success(f"Verification: `{arg}` must exit 0 before a turn "
                          "that changed files finishes.")

    elif cmd == "goal":
        from ..verify import command_text, detect_verify_command, no_check_reason
        if not arg:
            current = (command_text(agent.goal_cmd)
                       if agent.goal_cmd is not None else "(off)")
            print_info(
                f"Goal mode: {current}\n"
                "  /goal <command>  iterate the next task until this exits 0\n"
                "  /goal auto       re-detect the project's check\n"
                "  /goal off        plain-text messages get one turn again\n"
                "Unlike /verify, a failed check re-runs the WHOLE task with "
                f"the failure fed back, up to {agent.goal_max_iters} "
                "iteration(s), instead of ending the turn.")
        elif arg == "off":
            agent.goal_cmd = None
            print_info("Goal mode off - plain-text messages get a single "
                       "chat turn again.")
        elif arg == "auto":
            detected = detect_verify_command(agent.cwd, agent.language_context)
            refused = project_checks.goal_refusal(agent, detected) if detected else ""
            agent.goal_cmd = None if refused else detected
            agent.goal_detected = True
            reason = None if detected else no_check_reason(agent.cwd, agent.language_context)
            if reason:
                print_warning("This project has a pytest setup but no check "
                              "can run. " + reason)
            elif detected is None:
                print_warning(
                    "No obvious check found in this project (looked for a "
                    "verify key in .localcoder/config.toml, Cargo.toml, go.mod, "
                    "a package.json test script, and a pytest setup). "
                    "Set one with /goal <command>.")
            elif refused:
                print_warning(refused)
                return agent.quit_requested
            else:
                print_success(
                    f"Goal mode: `{command_text(detected)}` must exit 0, up "
                    f"to {agent.goal_max_iters} iteration(s) per task.")
        else:
            agent.goal_cmd = arg
            agent.goal_detected = False
            print_success(
                f"Goal mode: `{arg}` must exit 0, up to "
                f"{agent.goal_max_iters} iteration(s) per task, with each "
                "failure's output fed back for another attempt.")

    elif cmd == "review":
        diff = agent.session_diff()
        if not diff.strip():
            print_info("No changes to review this session.")
        else:
            reviewer = agent._reviewer
            if reviewer is None:
                # No reviewer configured (coder_review is off) - build one now.
                from ..reviewer import reviewer_for_agent
                reviewer = reviewer_for_agent(
                    agent.backend, agent.mode, agent.restricted, force=True,
                    payer=agent.payer)
            if reviewer is None:
                print_warning(
                    "No reviewer available for this session "
                    "(restricted sessions run no reviewer).")
            else:
                result = reviewer.review(diff, agent._review_task)
                warning = reviewer.failure_warning(result)
                model = ("separate reviewer model" if reviewer.heterogeneous
                          else "review pass")
                if warning:
                    print_warning(warning)
                elif result.approved:
                    print_success(f"Approved - the {model} found no blocking issues.")
                    if result.notes:
                        console.print(f"[dim]{safe_markup(result.notes)}[/dim]")
                else:
                    n = len(result.blocking)
                    print_warning(
                        f"The {model} flagged {n} blocking issue"
                        f"{'s' if n != 1 else ''}:")
                    for b in result.blocking:
                        console.print(f"  - {safe_markup(b)}")
                    if result.notes:
                        console.print(f"[dim]{safe_markup(result.notes)}[/dim]")
                # A truncated diff means the verdict above - approved or
                # blocking - covers only what the reviewer actually saw, not
                # the whole change; say so regardless of which branch printed.
                partial = reviewer.partial_warning(result)
                if partial:
                    print_warning(partial)

    elif cmd == "hooks":
        from .hooks_cli import handle_hooks_command
        handle_hooks_command(arg, agent)
        if notes := agent.notes_news():
            print_info(notes[2])

    elif cmd == "scope":
        if not arg:
            current = agent.scope or "(none)"
            print_info(f"Scope: {current}")
        else:
            agent.scope = arg if arg != "clear" else None
            if agent.scope:
                print_success(f"Scope set to '{agent.scope}'")
            else:
                print_info("Scope cleared - all files accessible.")

    else:
        print_info(f"Unknown command: /{cmd}  (try /help)")

    return False
