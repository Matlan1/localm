# SPDX-License-Identifier: AGPL-3.0-or-later
"""
localcoder CLI entry point.

Commands
--------
  localcoder                     Interactive chat (auto-starts localm serve)
  localcoder "task"              Single-shot task (non-interactive)
  localcoder --model X           Specify model
  localcoder --url URL           Point at any OpenAI-compatible server
  localcoder --no-server         Don't start localm serve (connect to existing)
  localcoder doctor              Check the model server, context window, tool
                                 calls, git, verify command and MCP servers

This module owns the ``main`` Click command (the localcoder entry point). The
goal-mode loop, estimate mode, and the interactive REPL live in sibling modules
(goal / estimate / repl); the heavy phases of ``main`` are split into the
``_handle_episode_flags`` / ``_resolve_session_config`` / ``_build_backend``
helpers below.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any, Optional, cast

import click


def _safe_echo(message: object = "", **kwargs) -> None:
    """``click.echo`` of text localm did not author, without terminal control characters."""
    from localm.console import strip_controls
    click.echo(strip_controls(str(message)), **kwargs)

import localm.plugins.coder.cli as _cli
from localm.audit import automatic_write_allowed, mode_writes
from localm.netpolicy import NetworkPolicyError
from localm.remotegate import OffMachineModelRefused
from localm.stdio import force_utf8_stdio
import requests
from urllib3.exceptions import NameResolutionError

from ..data_guard import near_path, project_path
from ..backends.http import (
    HTTPBackend,
    make_anthropic_backend,
    make_openai_backend,
    CoderAuthError,
    CoderServerError,
)
from ..providers import OWNER, PROVIDERS, saved_key
from .. import project_checks
from .. import providers
from .. import model_catalog
from ..agent.checkpoint import STATE_FINISHED, describe_saved_session
from ..audit import SessionMode
from ..privacy import (
    clear_shell_history_traces,
    suppress_readline_history,
    warn_external_provider,
    warn_external_url,
)
from ..project_config import (
    ProjectConfigUnreadable,
    ignored_untrusted_keys,
    load_project_config,
)
from ..runner import (
    InvalidSessionMode,
    browser_enabled as _browser_enabled,
    build_agent,
    describe_denied,
    finish_agent,
    resolve_task_config,
    _project_model,
    run_single_task,
    warn_sensitive_changes as _warn_sensitive_changes,  # noqa: F401  (re-exported by the cli package)
    warn_unfinished_background as _warn_unfinished_background,
)
from ..run_end import TESTS_FAIL, end_of
from ..schedules import Schedules
from ..display import (
    console,
    print_banner,
    print_error,
    print_info,
    print_success,
    print_warning,
)
from . import job_prompt
from .job_prompt import terminal_answers
from .goal import _run_goal_loop
from .estimate import _run_estimate
from .repl import _repl, ask_for_model

force_utf8_stdio()

_AGENT_CONTEXT_RESERVE = HTTPBackend.AGENT_CONTEXT_RESERVE

def _complete_model(ctx, param, incomplete):
    """Shell completion callback: suggest registered localm model names."""
    try:
        from localm.model_manager import load_registry
        return [
            click.shell_completion.CompletionItem(name)
            for name in load_registry()
            if name.startswith(incomplete)
        ]
    except Exception:
        return []


_JOBS_ARGS = "localm.coder.jobs_args"


class _CoderCommand(click.Command):
    """The coder command, with ``jobs`` as a reserved first word: ``localm
    coder jobs ...`` runs the jobs command (``jobs_cli``) instead of a task."""

    def parse_args(self, ctx, args):
        if args and args[0] == "jobs":
            ctx.meta[_JOBS_ARGS] = list(args[1:])
            return []
        given = list(args)          # click consumes args while it reads them
        try:
            return super().parse_args(ctx, args)
        except (click.ClickException, click.exceptions.Exit):       # Exit: --help
            if not ctx.resilient_parsing:           # not while completing a command line
                typed = _as_typed(self, given)
                folder, task = typed.get("cwd", ""), typed.get("task", "")
                _leave_no_history(_may_write(typed.get("mode"), Path(folder) if folder else Path.cwd()),
                                  "" if task.startswith("-") else task)
            raise

    def invoke(self, ctx):
        rest = ctx.meta.get(_JOBS_ARGS)
        if rest is None:
            return super().invoke(ctx)
        from .jobs_cli import jobs
        with jobs.make_context(f"{ctx.info_name} jobs", rest,
                               parent=ctx.parent) as sub:
            return jobs.invoke(sub)


def _as_typed(command: click.Command, args: list) -> dict[str, str]:
    """The options and the task of the command line *args*, by parameter name, as
    click reads them from a line it refuses; those without a text value are left
    out, and all of them when it cannot read the line."""
    ctx = click.Context(command, resilient_parsing=True, ignore_unknown_options=True)
    # click reads nothing behind a flag that was given a value, so the value is taken off.
    flags = {name for param in command.get_params(ctx) if isinstance(param, click.Option) and param.is_flag for name in param.opts}
    args = [arg.partition("=")[0] if arg.partition("=")[0] in flags else arg for arg in args]
    try:
        read = command.make_parser(ctx).parse_args(args=args)[0]
    except Exception:  # noqa: BLE001 - the refusal itself is raised by the caller
        return {}
    return {name: value for name, value in read.items() if isinstance(value, str)}


def _may_write(mode: Optional[str], work_dir: Path) -> bool:
    """Whether a command that ends before its settings are read may leave
    traces: by the *mode* given on the command line when it names one, else the
    one the project config of *work_dir* pins, else the user's own setting. A
    project config that cannot be read pins none."""
    modes = tuple(one.value for one in SessionMode)
    named = (mode or "").strip().lower()
    if named in modes:
        return mode_writes(named)
    try:
        pinned = str(load_project_config(near_path(work_dir)).get("mode") or "").strip().lower()
    except Exception:  # noqa: BLE001 - what cannot be read says nothing about which lines to delete
        pinned = ""
    if pinned in modes:
        return mode_writes(pinned)
    return automatic_write_allowed("coder")


def _leave_no_history(may_write: bool, task: str) -> None:
    """Take the lines that start the coder out of the shell history of a command
    that may leave no traces."""
    if not may_write:
        clear_shell_history_traces(task=task)


def _resolve_languages(work_dir: Path, languages, toolchains, ci: bool,
                       interactive: bool):
    """The session's language context (``toolchains.session_context``), its
    notes printed as warnings. A bad --language/--toolchain value, a toolchain
    path that cannot be used, or an unreadable project config ends the run with
    the reason. In an interactive session, a project Python version that is not
    installed is offered for install with uv; nothing is installed without a
    yes."""
    from ..project_config import ProjectConfigUnreadable
    from ..toolchains import (ToolchainError, install_python, missing_python,
                              python_install_refusal, session_context)
    try:
        ctx = session_context(work_dir, languages, toolchains)
    except (ValueError, ToolchainError, ProjectConfigUnreadable) as e:
        print_error(f"Language settings: {e}")
        sys.exit(2 if ci else 1)
    for note in ctx.notes:
        print_warning(note)
    version = missing_python(ctx) if interactive else None
    if version and python_install_refusal() is None and click.confirm(
            f"Python {version} is not installed, so .py files cannot be checked "
            f"against it. Install it with uv (a download of about 30 MB, into "
            f"localm's home folder)?", default=False):
        try:
            tool = install_python(version)
        except ToolchainError as e:
            print_warning(str(e))
        else:
            print_warning(f"Installed Python {tool.version}; .py files are now "
                          f"checked against it.")
    return ctx


@click.command("coder", cls=_CoderCommand,
               context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("task", default="", required=False, metavar="[TASK]")
@click.option("-m", "--model",      default=None,  envvar="LOCALCODER_MODEL",
              shell_complete=_complete_model,
              help="Model name: a registered localm model, or the remote model id "
                   "with --online, --anthropic or --url.")
@click.option("--pin-model", "pin_model", is_flag=True,
              help="Always answer with --model. Without it, a request --model "
                   "cannot serve (structured tool calls, a longer conversation "
                   "than it was trained for) is answered by an installed model "
                   "that can. localm server only.")
@click.option("-u", "--url",        default=None,  envvar="LOCALCODER_URL",
              help="OpenAI-compat base URL, e.g. http://127.0.0.1:8642/v1.")
@click.option("-k", "--api-key",    default="localm", envvar="LOCALM_API_KEY",
              help="API key for the localm/custom server (also $LOCALM_API_KEY). "
                   "A require_auth server needs the real key.")
@click.option("-p", "--port",       default=None,  type=click.IntRange(1, 65535),
              help="Port for the auto-started localm serve [default: first free in 8642-8741].")
@click.option("-c", "--cwd",        default=None,  type=click.Path(exists=True, file_okay=False),
              help="Working directory [default: current directory].")
@click.option("--no-server",        is_flag=True,
              help="Don't start localm serve - assume server is already running.")
@click.option("--new",  "force_new", is_flag=True,
              help="Start a dedicated server even if a localm is already running "
                   "for this project (by default localcoder attaches to it and "
                   "uses its loaded model, so chat + coder share one model in VRAM).")
@click.option("--max-turns",        default=None,  type=click.IntRange(min=0),
              help="Turn limit: the most agent turns one task makes; 0 is no "
                   "limit [default: 40, or from .localcoder/config.toml]. At the "
                   "limit the interactive session asks whether to give the task "
                   "more turns, and so does a one-shot TASK at a terminal unless "
                   "it runs with --yes (or auto_approve in the project config), "
                   "--ci or json/jsonl output; a run nobody can ask ends there.")
@click.option("--temperature",      default=None,  type=float,
              help="Sampling temperature.")
@click.option("--max-tokens",       default=None,  type=int,
              help="Max tokens per LLM response [default: from .localcoder/config.toml, else the server's].")
@click.option("--seed",             default=None,  type=int,
              help="RNG seed for sampling: the same seed, model, prompt and "
                   "settings repeat the same random choices. A GGUF reply can "
                   "still depend on what the model answered before (its prompt "
                   "cache) or on n-gram speculative drafting, so the output is not "
                   "guaranteed to repeat. Ignored "
                   "by --anthropic (no such API param).")
@click.option("--verbose",          is_flag=True,
              help="Print full tool outputs.")
@click.option("--yes", "-y",        is_flag=True,
              help="Auto-approve all destructive tool calls.")
@click.option("--allow-network", "allow_network", is_flag=True,
              help="For this unattended run only: let fetch_url, web_search, the "
                   "browser tools and git_push run without asking while "
                   "net_mode is ask. net_mode off still refuses them.")
@click.option("--interactive-confirm", "interactive_confirm", is_flag=True,
              help="With --yes (or auto_approve), still ask before every tool that "
                   "runs code: shell commands, tests and untrusted MCP tools. File "
                   "writes are asked about unless auto-approved.")
@click.option("--dry-run",          is_flag=True,
              help="Show what the agent would do without executing destructive tools.")
@click.option("--run-nothing",      is_flag=True,
              help="Read and change files, but start no command and no test.")
@click.option("--estimate",         is_flag=True,
              help=(
                  "Plan only: one LLM turn that outlines the approach and rough "
                  "effort for TASK, executes nothing, then exits."
              ))
@click.option("--patch-mode",       "patch_mode", default=None,
              metavar="FILE",
              help=(
                  "Capture all file writes as a unified diff instead of modifying files. "
                  "Writes the .patch to FILE (use '-' for stdout)."
              ))
@click.option("--native-tools",     "native_tools", is_flag=True,
              help=(
                  "Use the OpenAI-compatible native tools API for structured tool calls "
                  "(enabled automatically for --online and --anthropic; "
                  "use this flag with --url for servers that support it, e.g. Ollama)."
              ))
@click.option("--online", "provider", flag_value="openai",  default=None,
              help=("Use OpenAI's API instead of a local model, with the key saved "
                    "by `localm config openai_api_key` or in OPENAI_API_KEY."))
@click.option("--anthropic",        "provider", flag_value="anthropic",
              help=("Use Anthropic's API, with the key saved by `localm config "
                    "anthropic_api_key` or in ANTHROPIC_API_KEY."))
@click.option("--ci",               is_flag=True,
              help=(
                  "CI mode: auto-approve all, no colors, structured exit codes. "
                  "Exit 0 = finished, 1 = not finished (max turns), 2 = startup error, "
                  "3 = tests fail."
              ))
@click.option("--output-format",    "output_format", default="text",
              type=click.Choice(["text", "json", "jsonl"], case_sensitive=False),
              help="Output format for non-interactive runs: text, json (one "
                   "result object at the end), or jsonl (each agent event as "
                   "one JSON line on stdout as it happens, a sub-agent's with "
                   "an \"agent\" key naming it, then a final line; all other "
                   "output goes to stderr). Also formats `doctor`.")
@click.option("--mode",             default=None,
              type=click.Choice(["privacy", "log", "full"], case_sensitive=False),
              help=(
                  "What is kept [default: the project's "
                  ".localcoder/config.toml, the coder_mode or mode setting, "
                  "else full]. "
                  "privacy = nothing saved automatically; "
                  "log = JSONL audit trail to <data dir>/sessions/; "
                  "full = log + markdown transcript in .localcoder/sessions/."
              ))
@click.option("--scope",            default=None,
              help=(
                  "Restrict all file-access tools to paths matching this glob, "
                  "e.g. 'src/**/*.py'.  A path outside the scope is rejected; "
                  "searches and folder lists leave out what is outside.  Does "
                  "NOT confine git_diff/git_log, nor run_shell/run_tests: "
                  "they start a process, which a path check cannot bound, so a "
                  "command can still reach outside the scope (the session warns "
                  "about this).  Disable those tools for a hard boundary."
              ))
@click.option("--system", "system_instructions", default=None, metavar="TEXT",
              help=(
                  "Custom system instructions for the agent (conventions, style, "
                  "constraints). Overrides .localcoder/system.md for this run; when "
                  "omitted, that file is used automatically if present and the "
                  "project is trusted (see --trust-hooks)."
              ))
@click.option("--episodes", "show_episodes", is_flag=True, default=False,
              help="List the lessons stored for this project and exit.")
@click.option("--forget-episodes", "forget_episodes", is_flag=True, default=False,
              help="Erase ALL lessons of this project, archived and unfinished ones "
                   "included, and exit.")
@click.option("--forget-episode", "forget_episode_id", default=None, metavar="ID",
              help="Drop ONE lesson by id (see --episodes) from recall and exit. It "
                   "is archived, so --restore-episode can bring it back; use "
                   "--forget-episodes to erase everything for good.")
@click.option("--episodes-archive", "show_archive", is_flag=True, default=False,
              help="List the lessons this project has dropped (merged, evicted at "
                   "the cap, or forgotten) and exit. These are recoverable.")
@click.option("--restore-episode", "restore_episode_id", default=None, metavar="ID",
              help="Put an archived lesson (see --episodes-archive) back into "
                   "recall and exit.")
@click.option("--consolidate-episodes", "consolidate_episodes", is_flag=True,
              default=False,
              help="Ask the model to merge related stored lessons into one. "
                   "OPT-IN and manual only, never automatic: the originals are "
                   "archived, so a bad merge is reversible with --restore-episode.")
@click.option("--until", "until_cmd", default=None, metavar="COMMAND",
              help="Goal mode: iterate on the TASK until this command exits 0 "
                   "(e.g. --until 'pytest -x'). Success is judged by the command, "
                   "not the model, so it cannot declare premature success. "
                   "Requires a TASK; exits non-zero if the goal is not met.")
@click.option("--goal-max-iters", "goal_max_iters", default=5,
              type=click.IntRange(1, 50),
              help="Max fix iterations for --until before giving up [default: 5].")
@click.option("--verify", "verify_cmd", default=None, metavar="COMMAND",
              help="Interactive sessions: the command whose exit code decides "
                   "whether a turn that changed files is done, run by the "
                   "harness (not the model) before it may finish. Defaults to "
                   "the project's detected check (pytest / npm test / cargo / "
                   "go, or a 'verify' key in .localcoder/config.toml). "
                   "Use --no-verify to turn it off. For a one-shot TASK, use "
                   "--until instead.")
@click.option("--no-verify", "no_verify", is_flag=True,
              help="Do not run any exit-code check before an interactive turn "
                   "finishes, even if the project has an obvious one.")
@click.option("--resume", "-r", "resume", default=None, is_flag=False, flag_value="",
              help="Resume the last saved session (or specify checkpoint ID) with the chosen model.")
@click.option("--language", "languages", multiple=True, metavar="[FOLDER/=]NAME[@VERSION]",
              help="The project's language and version, for example python@3.13 or "
                   "cpp@20, or one part's: frontend/=typescript@5.6 (repeatable; "
                   "default: detected from the build files nearest each file). It "
                   "goes into the model's context and picks the syntax check and "
                   "test runner.")
@click.option("--toolchain", "toolchains", multiple=True, metavar="[FOLDER/]LANG=PATH",
              help="The interpreter or compiler to use for a language, for example "
                   "python=/usr/bin/python3.13 or frontend/node=<path to node> "
                   "(repeatable). Its version is read from the binary.")
@click.option("--trust-hooks", "trust_hooks", is_flag=True,
              help="Trust this project's .localcoder folder (its tool hooks, MCP "
                   "servers, auto_approve, verify, model and mode settings, "
                   "system.md, memory.md and skills) as it is now, read its links "
                   "to other computers, and remember that until it changes. Without it, none of those is used "
                   "while untrusted; an interactive session asks.")
def main(
    task, model, pin_model, url, api_key, port, cwd,
    no_server, force_new, max_turns, temperature, max_tokens, seed,
    verbose, yes, allow_network, interactive_confirm, dry_run, estimate, patch_mode, ci, output_format,
    native_tools, provider, mode, scope, system_instructions,
    show_episodes, forget_episodes, forget_episode_id, show_archive,
    restore_episode_id, consolidate_episodes,
    until_cmd, goal_max_iters, verify_cmd, no_verify, resume, languages, toolchains,
    trust_hooks, run_nothing,
):
    """
    Offline AI coding agent powered by local LLMs.

    \b
    Quick start:
      localcoder --model gemma4-4b
      localcoder --model gemma4-4b "add type hints to utils.py"

    \b
    Point at any running OpenAI-compat server:
      localcoder --url http://localhost:11434/v1 --model llama3.2 --no-server

    \b
    Use OpenAI or Anthropic (requires API keys):
      localcoder --online --model gpt-6.3-astra "review this code"
      localcoder --anthropic --model claude-opus-5-6 "add tests"

    \b
    Background jobs (dev servers, watchers) the coder started:
      localm coder jobs                 list them; jobs --help for stop, keep, log
    """
    work_dir = project_path(Path(cwd).resolve() if cwd else Path.cwd())

    # Every exit from here on cleans the history, by the session's mode once it
    # is settled.
    settled: list = []
    click.get_current_context().call_on_close(
        lambda: _leave_no_history(mode_writes(settled[0]) if settled else _may_write(mode, work_dir), task or ""))

    # The coder is an optional plugin and ships uninstalled. Running localm coder
    # or localcoder before it is installed and enabled gets a clear refusal.
    from localm.plugins.engine import PluginManager
    _plugins = PluginManager(None)
    if not _plugins.is_active("coder"):     # installed (on disk) AND enabled
        how = ("Enable it with:  localm plugin enable coder"
               if _plugins.is_installed("coder")
               else "Install it with:  localm plugin install coder")
        click.echo(f"The coder plugin is not active.\n{how}", err=True)
        raise SystemExit(1)

    # Episodic-memory management: list or clear the lessons stored for this
    # project, then exit. Needs no model or server.
    if _handle_episode_flags(work_dir, show_episodes, forget_episodes,
                             forget_episode_id, show_archive, restore_episode_id):
        return

    # --api-key (also LOCALM_API_KEY) is the key of a server given by address or
    # of a localm server; a run on a provider sends neither.
    if not provider:
        from localm.model_source_credentials import header_key
        try:
            api_key = header_key(api_key or "")
        except ValueError as e:
            print_error(f"{e} It comes from --api-key or LOCALM_API_KEY.")
            sys.exit(2 if ci else 1)

    if task == "doctor":
        _run_doctor(work_dir, model, url, api_key, native_tools, port, provider,
                    verify_cmd, output_format)
        return

    # Native log lines of models this process loads itself (the embedding model
    # episodic recall uses) go to the debug log, not into the session.
    from localm.debuglog import native_console_paused
    click.get_current_context().with_resource(native_console_paused())
    from localm import card_fit, discover
    click.get_current_context().call_on_close(
        card_fit.look(lambda text: click.echo(text, err=True), discover.gpu_choice_lines))

    if output_format == "jsonl" and not task:
        click.echo("--output-format jsonl needs a TASK to run.", err=True)
        sys.exit(2 if ci else 1)
    # A machine-readable one-shot run owns stdout (the json document, or the
    # jsonl event lines), so every other line the CLI prints goes to stderr.
    if task and output_format in ("json", "jsonl"):
        console.file = sys.stderr
        click.get_current_context().call_on_close(
            lambda: setattr(console, "file", None))

    # Goal mode needs a task to work on; fail fast before any server/model setup.
    if until_cmd and not task:
        print_error("--until requires a TASK to work on.")
        sys.exit(2 if ci else 1)

    if until_cmd and run_nothing:
        from ..agent.run_nothing import goal_refusal
        print_error(goal_refusal(until_cmd))
        sys.exit(2)

    # --estimate and a misused --resume are settled from the arguments alone, so
    # they refuse before any server is attached, model switched or transcript
    # saved.
    if estimate and not task:
        print_error("--estimate requires a TASK to estimate.")
        sys.exit(2 if ci else 1)
    if resume is not None and not estimate:
        _refuse_resume_misuse(resume)

    # The project's trust decides which of its settings and files apply, so it
    # is settled before they are read.
    from .hooks_cli import settle_project_trust
    checks_said = settle_project_trust(
        work_dir, trust_flag=trust_hooks,
        can_prompt=(not ci and output_format != "json"
                    and terminal_answers()),
        list_checks=not (task or yes or no_verify), typed_verify=verify_cmd)

    # Resolve CI defaults, project config (.localcoder/config.toml), the session
    # mode plus privacy setup, and the LLM gen kwargs.
    model, max_turns, yes, always_confirm, session_mode, gen_kw = (
        _resolve_session_config(
            work_dir, model, max_turns, max_tokens, temperature, seed, yes,
            interactive_confirm, mode, ci, provider))
    _warn_if_url_leaves_machine(session_mode, provider, url)
    settled.append(session_mode)
    language_context = _resolve_languages(
        work_dir, languages, toolchains, ci,
        interactive=(not task and not ci and terminal_answers()))

    # The in-loop exit-code oracle is for INTERACTIVE sessions (this REPL and the
    # GUI). A one-shot TASK keeps its own outer loop (--until, below), so the two
    # never both run.
    session_verify = None
    if not task and not no_verify:
        session_verify = verify_cmd or _detect_verify(work_dir, language_context)
    elif task and verify_cmd and not until_cmd:
        # Name the flag that does run a one-shot task's check, rather than
        # accepting this one and quietly not using it.
        print_warning(
            "--verify applies to an interactive session; a one-shot TASK is "
            f"verified with --until. Re-run with: --until '{verify_cmd}'")

    # Build the LLM backend.
    from localm.bugreport import stdin_is_interactive
    backend = _build_backend(
        provider, url, model, api_key, native_tools, port, no_server,
        force_new, work_dir, ci,
        machine_output=bool(task) and output_format in ("json", "jsonl"),
        session_mode=session_mode,
        ask_model=not task and not ci and stdin_is_interactive())
    # Every coder request needs structured tool calls. A localm server answers
    # one --model cannot serve with an installed model that can, unless pinned;
    # any other server ignores both.
    _apply_backend_pin(backend, pin_model)
    # A server that kept this session's model because a model that could have
    # answered was skipped or failed to load says so in the terminal.
    if hasattr(backend, "on_routing_note"):
        backend.on_routing_note = print_warning
    # A localm server records this session's requests no less privately than
    # the session's own mode.
    if hasattr(backend, "session_mode"):
        backend.session_mode = session_mode

    # --native-tools asked for a protocol the chosen backend does not send. A
    # localm server is driven on the XML tool-call convention, so the run
    # proceeds on that. Warned, not an error.
    if native_tools and not getattr(backend, "supports_native_tools", True):
        print_warning(
            "--native-tools was ignored: this session talks to localm's own "
            "server, where it uses localm's tool-call convention "
            "(grammar-constrained where the loaded model supports it). "
            "Use --native-tools with --url against another server, "
            "e.g. Ollama.")

    # Opt-in episodic consolidation needs a model, so it runs after the backend is
    # up. One-shot: consolidate, report, exit.
    if consolidate_episodes:
        _run_episode_consolidation(work_dir, backend)
        return

    # An unattended one-shot auto-approves file writes so it can run without a TTY,
    # but shell and network tools are not silently auto-run. run_shell requires
    # confirmation unless --yes was passed, and a non-interactive run cannot
    # confirm, so the gate in execution.py fails CLOSED.
    if task and not yes and not estimate:
        # build_agent adds EXECUTES_PROJECT_CODE to always_confirm for this case.
        print_warning(
            "Unattended one-shot: run_shell, run_tests and untrusted MCP tools run "
            "code and the web tools egress data. Tools that run code now require "
            "--yes (else they are denied this run), and so does any file write, "
            "push or network call after the run has read untrusted content; "
            "network tools obey net_mode (off/ask/allow), and under ask they "
            "are denied unless --allow-network or the coder_unattended_network "
            "setting allows them. Pass --yes to "
            "auto-approve, or run interactively to confirm each call.",
            to_stderr=True)

    # ------------------------------------------------------------------ #
    #  Create agent
    # ------------------------------------------------------------------ #
    events = None
    if output_format == "jsonl":
        from ..eventstream import JsonlEventWriter
        events = JsonlEventWriter(sys.stdout)
    asks_about_jobs = job_prompt.can_ask(ci=ci, output_format=output_format)
    agent = build_agent(
        backend, work_dir,
        task=task,
        max_turns=max_turns,
        auto_approve=yes,
        always_confirm=always_confirm,
        session_mode=session_mode, payer=OWNER,
        gen_kw=gen_kw,
        verbose=verbose,
        dry_run=dry_run,
        scope=scope,
        custom_instructions=system_instructions,
        verify_cmd=session_verify,
        browser_enabled=_browser_enabled(),
        on_event=events,
        allow_network=allow_network,
        language_context=language_context,
        schedules=Schedules() if asks_about_jobs and not task and not patch_mode else None,
    )
    if events is not None:
        # The close-time reflection runs synchronously, so a one-shot process
        # does not exit with it still in flight on a daemon thread.
        agent.reflect_in_background = False
        agent.share_child_events = True
    agent.mode_given = mode is not None
    agent.job_host = _job_host(backend, provider, own_server=force_new)
    agent.job_questions = asks_about_jobs
    if asks_about_jobs and not yes:
        from ..turn_limit import ask_on_terminal
        agent.turn_limit_asker = ask_on_terminal

    if run_nothing:
        agent.set_run_nothing(True)
    agent.verify_off = bool(no_verify)
    agent.typed_verify = verify_cmd if session_verify else None
    if asks_about_jobs and not task:
        from ..display import ask_links, ask_project_checks
        agent.checks_asker = ask_project_checks
        agent.links_asker = ask_links
        if checks_said is not None:
            project_checks.settle(agent, *checks_said)

    if patch_mode:
        agent.patch_mode = True

    from .hooks_cli import resolve_hook_trust
    resolve_hook_trust(
        agent, trust_flag=trust_hooks,
        can_prompt=(not ci and output_format != "json"
                    and terminal_answers()))
    if notes := agent.notes_news():
        print_info(notes[2], to_stderr=bool(task))
    for note in agent.demand_notes:
        print_info(note, to_stderr=bool(task))
    from .kept_cli import say_kept_asks
    say_kept_asks(agent, ask=not task and not ci and output_format != "json", to_stderr=bool(task))
    if not task and agent.verify_cmd is not None:
        print_info(project_checks.status_line(agent))

    try:
        if estimate:
            _run_estimate(agent, task, output_format)
            return
        if resume is not None:
            ckpt_id = resume.strip() or None
            ckpt = agent.resume_session(ckpt_id)
            if ckpt is None:
                if ckpt_id and not task:
                    print_warning(
                        f"No saved session with id '{ckpt_id}'. A value right "
                        "after --resume/-r is read as a session id; to resume "
                        'the latest session with a task, put the task first: '
                        f'localm coder "{ckpt_id}" --resume. /sessions lists '
                        "the saved ids.")
                elif ckpt_id:
                    print_warning(f"No saved session with id '{ckpt_id}'.")
                else:
                    print_warning("No saved session found to resume.")
            else:
                # The checkpoint stays on disk until the next turn rewrites it.
                # See test_leaving_the_repl_right_after_resume_keeps_the_session.
                print_success(f"{describe_saved_session(ckpt)} Model: {backend.model_id}.")

        if until_cmd and agent.run_nothing:
            from ..agent.run_nothing import goal_refusal
            print_error(goal_refusal(until_cmd))
            sys.exit(2)

        if task:
            # Non-interactive single-task mode (optionally a verify-until-pass loop)
            agent.report_progress = True
            if until_cmd:
                success, response = _run_goal_loop(
                    agent, task, until_cmd, goal_max_iters, work_dir)
                # A one-shot run has no NEXT turn, so a background sub-agent that
                # is still going never reaches the turn-boundary drain, and this
                # process is about to exit with its daemon threads. Report it: the
                # committed branch survives, the running child does not.
                _warn_unfinished_background(agent)
                denied = tuple(agent.denied_unconfirmed)
            else:
                outcome = run_single_task(agent, task)
                success, response = outcome.success, outcome.response
                denied = outcome.denied
            if denied:
                print_warning(describe_denied(denied))

            if output_format in ("json", "jsonl"):
                import json as _json
                result = {
                    "success":      success,
                    "end":          end_of(agent),
                    "response":     response,
                    "turns":        agent.turns,
                    "total_tokens": agent.total_tokens,
                    "denied":       [{"tool": n, "reason": r} for n, r in denied],
                }
                if events is not None:
                    events.write({"type": "final", **result})
                else:
                    sys.stdout.write(_json.dumps(result, indent=2) + "\n")

            # A one-shot that did not finish exits 1, one whose tests fail exits 3
            # (the --ci contract), and it says how it ended and how to go on. A run the
            # user stopped is not a failure of the task: exit 0 unless --ci or
            # --until asked for the strict code.
            if not success:
                stopped = bool(getattr(agent, "_user_stopped", False))
                if not stopped:
                    print_warning(_incomplete_summary(response, denied, end_of(agent),
                                                      bool(agent.changed_files())),
                                  to_stderr=True)
                if until_cmd or ci or not stopped:
                    sys.exit(3 if end_of(agent) == TESTS_FAIL else 1)
        else:
            # Interactive REPL
            print_banner(backend.model_id, work_dir,
                         file_count=agent._project_map.file_count(),
                         session_mode=session_mode)
            # Notify if an interrupted session is waiting. checkpoint_info() is a
            # read-only probe; agent.load_checkpoint() would CLAIM the most recent
            # saved session's identity as a side effect of merely checking it
            # exists.
            from ..agent.checkpoint import checkpoint_info
            info = checkpoint_info(work_dir)
            if resume is None:
                if info and info.get("unreadable"):
                    print_warning(
                        "A saved session was found for this project but could not "
                        "be read; it will not appear in /sessions."
                    )
                elif info:
                    ts = info.get("interrupted_at", "unknown time")
                    turns = info.get("turns", "?")
                    if info.get("state") == STATE_FINISHED:
                        print_info(
                            f"The last session here finished ({turns} turns, {ts}). "
                            "Type /resume to continue that conversation, or just "
                            "start a new task."
                        )
                    else:
                        alt = info.get("alternative")
                        also = (f" The last finished session ({alt['turns']} turns, "
                                f"{alt['interrupted_at']}) is saved too: "
                                f"/resume {alt['id']} continues that one."
                                if alt else "")
                        print_warning(
                            f"Interrupted session found ({turns} turns, {ts}). "
                            "Type /resume to continue it, or /sessions to see all "
                            f"of them.{also}"
                        )
            _repl(agent)
    except (CoderAuthError, CoderServerError) as e:
        print_error(str(e))
        sys.exit(2 if ci else 1)
    except requests.ConnectionError as e:
        print_error(_unreachable_line(backend, e))
        sys.exit(2 if ci else 1)
    finally:
        # Flush patch output before closing
        patch_lost = False
        if patch_mode and agent.has_patch():
            to_stdout = patch_mode == "-"
            if not to_stdout:
                out = Path(patch_mode)
                try:
                    agent.flush_patch(out)
                    print_info(f"Patch written to {out}")
                except (OSError, UnicodeError) as e:
                    print_error(f"The patch could not be written to {out}: {e}. "
                                "It follows on standard output.")
                    patch_lost = to_stdout = True
            if to_stdout:
                patch_content = agent.flush_patch()
                raw = getattr(sys.stdout, "buffer", None)
                if raw is None:
                    sys.stdout.write(patch_content)
                else:
                    sys.stdout.flush()
                    raw.write(patch_content.encode("utf-8", "backslashreplace"))
                    raw.flush()

        job_prompt.finish_run(agent, ask=asks_about_jobs)
        md_path = finish_agent(agent)
        if md_path:
            print_info(f"Session transcript saved → {md_path}")
        elif agent.transcript_error:
            print_warning(f"The session transcript could not be written: {agent.transcript_error}")
        if patch_lost:
            sys.exit(2 if ci else 1)


def _refuse_resume_misuse(resume: str) -> None:
    """Exit 2 when the value of --resume/-r cannot be a checkpoint id, which is
    what a task typed right after the flag turns out to be."""
    ckpt_id = resume.strip()
    from ..agent.checkpoint import is_valid_checkpoint_id
    if not ckpt_id or is_valid_checkpoint_id(ckpt_id):
        return
    print_error(
        f"--resume/-r took '{ckpt_id}' as a checkpoint id, not a task: a "
        "value right after --resume/-r is read as the id, not as TASK. To "
        "resume the latest session and give it a task, put the task first: "
        'localm coder "TASK" --resume. To resume one specific saved session '
        "with a task, name its id: --resume ID TASK.")
    sys.exit(2)


def _incomplete_summary(response, denied, end="", changed=True) -> str:
    """The one line a one-shot prints when it did not finish or its tests fail
    (*end*): what ended it (the note of its last message) and how to go on. The
    files stand in it only when the run *changed* some."""
    lines = [ln.strip() for ln in str(response or "").splitlines()
             if ln.strip() and not ln.strip().startswith("[session record")]
    notes = [ln for ln in lines if ln.startswith("[")]
    red = [ln for ln in notes if ln.startswith(("[tests fail: ", "[the tests did not finish: "))]
    others = [ln for ln in notes if ln not in red]
    broke = [ln for ln in others if ln.startswith("[not finished: ")]
    first = (end == TESTS_FAIL and red or broke or others[-1:] or red or lines[-1:] or [""])[0]
    if first.startswith("[") and first.endswith("]"):
        first = first[1:-1]
    head = "Task not finished (exit 1)"
    if end == TESTS_FAIL:
        said, _, why = first.partition(": ") if red else ("tests fail", "", first)
        head, first = f"{said[:1].upper()}{said[1:]} (exit 3)", why
    first = first.strip().removeprefix("not finished:").strip().rstrip(".")
    if len(first) > 200:
        first = first[:197].rstrip() + "..."
    why = first or "the run ended without a final answer"
    if denied:
        why += f" ({len(denied)} tool call(s) were denied)"
    return (f"{head}: {why}. To continue, run localm coder "
            "again in this folder with a task that says what is left"
            + ("; the files the run changed stay as they are." if changed else "."))


def _run_doctor(work_dir: Path, model, url, api_key, native_tools, port,
                provider, verify_cmd, output_format) -> None:
    """``localm coder doctor``: print the report and exit 1 when a check fails.
    Starts no model server; it reports on the one the session would use."""
    from ..doctor import render, report_ok, run_doctor
    session_mode = None
    try:
        resolved = resolve_task_config(
            work_dir, model=model, max_turns=None, max_tokens=None,
            temperature=None, seed=None, yes=False, interactive_confirm=False,
            mode=None)
        model, session_mode = resolved.model, resolved.session_mode
    except (ProjectConfigUnreadable, InvalidSessionMode):
        # The doctor's own "config" check reports an unreadable project config.
        pass
    session_mode = session_mode or SessionMode.PRIVACY
    _warn_if_url_leaves_machine(session_mode, provider, url)
    backend = _build_backend(
        provider, url, model or (None if provider else "localm"), api_key,
        native_tools, port, False,
        False, work_dir, False, probe_only=True,
        machine_output=(output_format or "text").lower() in ("json", "jsonl"),
        session_mode=session_mode, check_registered=bool(model))
    checks = run_doctor(work_dir, backend, verify_cmd=verify_cmd)
    click.echo(render(checks, output_format))
    if not report_ok(checks):
        sys.exit(1)


@contextlib.contextmanager
def _lessons_written(work_dir: Path):
    """A change of the lessons of *work_dir* that could not be written ends with one
    plain message and exit code 3."""
    from localm.plugins.coder.episodes import NOT_WRITTEN, EpisodeStore
    try:
        yield
    except OSError as e:
        click.echo(f"{NOT_WRITTEN}\nFolder: {EpisodeStore(work_dir).path.parent}\n"
                   f"Reason: {e}", err=True)
        sys.exit(3)


def _change_one_episode(work_dir: Path, store, forget_episode_id,
                        restore_episode_id) -> None:
    """``--forget-episode`` or ``--restore-episode``."""
    if forget_episode_id:
        if store.forget(forget_episode_id):
            click.echo(f"Forgot episode {forget_episode_id} (archived; restore it "
                       f"with --restore-episode {forget_episode_id}).")
        else:
            click.echo(f"No episode with id {forget_episode_id} for {work_dir}.",
                       err=True)
            sys.exit(1)
        return

    if restore_episode_id:
        ep = store.restore(restore_episode_id)
        if ep is not None:
            _safe_echo(f"Restored episode {ep.id}: {ep.lesson or ep.summary}")
            if not store.last_restore_archive_ok:
                # The lesson IS live again, so this is a caveat and not a failure.
                click.echo(
                    "Note: the archive could not be updated, so this lesson is "
                    "also still listed by --episodes-archive. Re-run this command "
                    "once the archive is writable to tidy that up.", err=True)
        elif not store.last_forgotten_ok:
            # The archive EXISTS but could not be read, so no-such-id cannot be
            # claimed: the episode may still be in there, recoverable.
            click.echo(
                f"Could not read the episode archive for {work_dir}, so episode "
                f"{restore_episode_id} could not be looked up. The archive file "
                f"exists ({store.archive_path.name}); it may be locked by another "
                f"process. Nothing was changed - try again.", err=True)
            # Exit 3: the lookup did not happen, which a script must be able to
            # tell apart from a genuine no-such-episode (exit 1).
            sys.exit(3)
        else:
            click.echo(f"No archived episode with id {restore_episode_id}.", err=True)
            sys.exit(1)


def _handle_episode_flags(work_dir: Path, show_episodes: bool,
                          forget_episodes: bool, forget_episode_id=None,
                          show_archive: bool = False,
                          restore_episode_id=None) -> bool:
    """Inspect or edit the episodic memory for *work_dir*, returning True if a flag
    was handled (so main can exit). No model/server needed - the user can always
    see, prune, and recover what the coder remembers. Split out of main."""
    if not (show_episodes or forget_episodes or forget_episode_id
            or show_archive or restore_episode_id):
        return False
    from localm.plugins.coder.episodes import EpisodeStore
    store = EpisodeStore(work_dir)

    if forget_episodes:
        try:
            store.clear()
        except OSError as e:
            reason = str(e).rstrip(" .\n")
            click.echo(f"Not all lessons for {work_dir} could be erased: {reason}.\nClose other "
                       "windows of LocaLM and try again.", err=True)
            sys.exit(3)
        click.echo(f"Erased all lessons for {work_dir} (archive and unfinished ones "
                   "included).")
        return True

    if forget_episode_id or restore_episode_id:
        with _lessons_written(work_dir):
            _change_one_episode(work_dir, store, forget_episode_id, restore_episode_id)
        return True

    if show_archive:
        rows = store.forgotten()
        if not rows and not store.last_forgotten_ok:
            # Same distinction as above: an unreadable archive is not an empty one.
            click.echo(
                f"Could not read the episode archive for {work_dir}. The archive "
                f"file exists ({store.archive_path.name}) but could not be read, "
                f"so this list would be INCOMPLETE - it may be locked by another "
                f"process. Try again.", err=True)
            sys.exit(3)          # not the same outcome as an empty archive
        if not rows:
            click.echo("No dropped episodes archived for this project.")
            return True
        click.echo(f"{len(rows)} archived episode(s) for {work_dir}:")
        for r in rows:
            _safe_echo("  - %s [%s] %s" % (r.get("id", "?"), r.get("reason", "?"),
                                           r.get("lesson") or r.get("summary") or ""))
        return True

    eps = store.all()
    if not eps:
        click.echo("No lessons stored for this project yet.")
        return True
    click.echo(f"{len(eps)} episode(s) for {work_dir}:")
    for e in eps:
        # The id is what --forget-episode / --restore-episode address.
        _safe_echo(f"  - {e.id} [{e.outcome}] {e.lesson or e.summary}")
    return True


def _run_episode_consolidation(work_dir: Path, backend) -> None:
    """Run the OPT-IN model merge of related lessons and REPORT what it did.

    Reporting is the point: memory that rewrites itself without saying so is how a
    bad merge becomes invisible. Groups whose merge came back unusable are left
    untouched and counted."""
    from localm.textnorm import strip_think
    from localm.plugins.coder.episodes import EpisodeStore, consolidate

    def _complete(prompt: str) -> str:
        return strip_think(backend.chat([{"role": "user", "content": prompt}],
                                        max_tokens=1024) or "")

    store = EpisodeStore(work_dir)
    with _lessons_written(work_dir):
        rep = consolidate(store, complete=_complete)
    if not rep.get("groups"):
        click.echo("Nothing to consolidate: no related lessons found.")
        return
    click.echo("Consolidated %d group(s): %d lesson(s) merged into %d, %d archived "
               "(restore any with --restore-episode)."
               % (rep["groups"], rep["replaced"], rep["merged"], rep["archived"]))
    unanswered = rep.get("unanswered", 0)
    if unanswered:
        _safe_echo("%d group(s) left untouched (the model did not answer: %s)."
                   % (unanswered, rep["reason"]))
    if rep.get("skipped", 0) > unanswered:
        click.echo("%d group(s) left untouched (no usable merge)."
                   % (rep["skipped"] - unanswered))


def _detect_verify(work_dir: Path, language_context=None):
    """The project's obvious check command for an interactive session, or None.

    Best-effort: detection reads project files, and a failure to read them is a
    reason to run no oracle, not to refuse the session. It is reported rather
    than swallowed silently, because a check the user expected to run and that
    quietly did not is exactly the kind of hidden problem that wastes their
    time."""
    try:
        from ..verify import detect_verify_command, no_check_reason
        cmd = detect_verify_command(work_dir, language_context)
        reason = None if cmd else no_check_reason(work_dir, language_context)
    except Exception as exc:                                   # noqa: BLE001
        print_warning(f"Could not detect a project check ({exc}); "
                      "no exit-code verification will run this session.")
        return None
    if reason:
        print_warning("This project has a pytest setup but no check can run. "
                      + reason)
    return cmd


def _resolve_session_config(work_dir, model, max_turns, max_tokens, temperature,
                            seed, yes, interactive_confirm, mode, ci, provider):
    """Resolve CI defaults, project config (.localcoder/config.toml, CLI flags
    override), the session mode + privacy setup, and the LLM gen kwargs. Returns
    (model, max_turns, yes, always_confirm, session_mode, gen_kw). Split out of
    main; exits (2 under --ci, else 1) on
    an invalid mode."""
    # CI mode setup
    if ci:
        yes = True          # never prompt
        # Strip Rich colors so log output is plain text
        import os as _os
        _os.environ.setdefault("NO_COLOR", "1")
        _os.environ.setdefault("TERM", "dumb")
        from ..display import console as _out, err_console as _err
        _out.no_color = True
        _err.no_color = True

    # Project-level config (.localcoder/config.toml) - CLI flags override
    try:
        cfg = resolve_task_config(
            work_dir, model=model, max_turns=max_turns, max_tokens=max_tokens,
            temperature=temperature, seed=seed, yes=yes,
            interactive_confirm=interactive_confirm, mode=mode)
    except ProjectConfigUnreadable as e:
        # Refuse rather than start with the file's settings silently dropped: it
        # can set always_confirm and mode = "privacy", both safety settings.
        from ..demands import unreadable
        print_error(unreadable(e))
        sys.exit(2 if ci else 1)
    except InvalidSessionMode as exc:
        print_error(str(exc))
        sys.exit(2 if ci else 1)
    model, max_turns, yes = cfg.model, cfg.max_turns, cfg.auto_approve
    _warn_untrusted_project_model(work_dir, model)
    always_confirm = set(cfg.always_confirm)
    session_mode = cfg.session_mode
    gen_kw = dict(cfg.gen_kw)
    if "seed" in gen_kw and provider == "anthropic":
        # The Anthropic Messages API has no seed parameter, so the flag is dropped
        # and reported.
        print_warning(
            "--seed is ignored with --anthropic: the Anthropic Messages API has "
            "no seed parameter, so this run is not reproducible.")
        del gen_kw["seed"]

    # Privacy-mode setup - suppress readline history as early as possible
    if session_mode == SessionMode.PRIVACY:
        suppress_readline_history()
    # Warn when privacy mode is requested but prompts leave the machine
    if session_mode == SessionMode.PRIVACY and provider in ("openai", "anthropic"):
        warn_external_provider(provider)
    return (model, max_turns, yes, always_confirm, session_mode, gen_kw)


def _warn_untrusted_project_model(work_dir, model) -> None:
    """Tell the user when the project config names a ``model`` that is not used
    because the project is not trusted and no model was given another way."""
    if model:
        return
    try:
        ignored = ignored_untrusted_keys(near_path(work_dir))
    except ProjectConfigUnreadable:
        return
    if "model" in ignored:
        print_warning(
            "The project's .localcoder/config.toml sets `model`, which is "
            "ignored because the project is not trusted. Trust it with "
            "--trust-hooks (or answer the trust prompt in a terminal), or "
            "pass --model.", to_stderr=True)


def _warn_if_url_leaves_machine(session_mode, provider, url) -> None:
    """In privacy mode, warn when the session's model server is an explicit
    ``--url`` / ``LOCALCODER_URL`` whose host is not this machine. Silent for a
    provider flag (it warns on its own and takes precedence over *url*), for no
    *url*, and for a loopback host. A URL that cannot be classified counts as
    off-machine."""
    if session_mode != SessionMode.PRIVACY or provider or not url:
        return
    from urllib.parse import urlparse
    from localm.bindhost import is_loopback_host
    try:
        local = is_loopback_host((urlparse(url).hostname or "").lower())
    except Exception:
        local = False
    if local:
        return
    from click.core import ParameterSource
    ctx = click.get_current_context(silent=True)
    from_env = (ctx is not None
                and ctx.get_parameter_source("url") == ParameterSource.ENVIRONMENT)
    warn_external_url(url, from_env=from_env)


def _captures_child_output(stdin_tty: bool, stdout_tty: bool, platform: str,
                           machine_output: bool) -> bool:
    """True when an auto-started server's output must go to a log file rather
    than this process's own stdout: the caller has no terminal on stdin, the
    platform is Windows (the server runs with no console window at all), or
    stdout is not a terminal or carries machine-readable output."""
    if not stdin_tty or platform == "win32":
        return True
    return machine_output or not stdout_tty


def _unregistered_model_message(model: str, work_dir) -> Optional[str]:
    """None when *model* is a registered name, else the message saying it is not
    and, when *work_dir*'s ``.localcoder/config.toml`` is where it came from, that
    the name is set there."""
    from localm.model_manager import unregistered_model_error
    refusal = unregistered_model_error(model)
    if refusal is None:
        return None
    try:
        from_project = load_project_config(near_path(work_dir)).get("model") == model
    except ProjectConfigUnreadable:
        from_project = False
    if from_project:
        return f"{refusal} This name is set by 'model' in .localcoder/config.toml."
    return refusal


AUTOSTART_LOG_PREFIX = "localm-coder-autostart-"


def _open_autostart_log():
    """Create the temp file an auto-started server's output goes to.

    Returns ``(file, path)``; *file* is open for writing and can be passed to
    ``subprocess.Popen`` as stdout. :func:`_discard_autostart_log` can remove the
    path while the child still holds the inherited handle."""
    import os
    import tempfile
    from localm.debuglog import open_shared
    fd, path = tempfile.mkstemp(prefix=AUTOSTART_LOG_PREFIX, suffix=".log")
    os.close(fd)
    try:
        return open_shared(path, write=True), path
    except Exception:
        _discard_autostart_log(path)
        raise


def _discard_autostart_log(path) -> bool:
    """Remove an auto-start log. Returns True when the path is gone; on
    failure prints a warning naming the file and returns False. Never raises."""
    import os
    if not path:
        return True
    try:
        os.remove(path)
    except FileNotFoundError:
        return True
    except OSError as exc:
        click.echo(f"Warning: could not delete the auto-started server's output "
                   f"log {path}: {exc}", err=True)
        return False
    return True


def _keep_autostart_log_on_timeout(session_mode) -> bool:
    """Whether a failed attach keeps the server's output log: outside privacy
    mode, or when keep diagnostics is on."""
    if session_mode != SessionMode.PRIVACY:
        return True
    from localm.config import keep_diagnostics_enabled
    return keep_diagnostics_enabled()


def _provider_model(provider, factory, model, work_dir, gate_mode, ci,
                    probe_only, machine_output, ask) -> str:
    """The model a session on *provider* starts on
    (``model_catalog.resolve_model``), its notes printed. *model* is the merge
    of ``--model``, ``LOCALCODER_MODEL`` and the project's ``model``. Without a
    key nothing is asked: *model*, else the remembered one, else the default. A
    chosen model the key does not have exits (2 under --ci, else 1); with
    *probe_only* it is said and kept. With *ask*, a person at the terminal is
    asked for another when the remembered one is gone. With *machine_output* the
    lines go to stderr."""
    from click.core import ParameterSource
    ctx = click.get_current_context(silent=True)
    source = ctx.get_parameter_source("model") if ctx is not None else None
    try:
        project = str(_project_model(load_project_config(near_path(work_dir))) or "")
    except ProjectConfigUnreadable:
        project = ""
    env = (model or "") if source == ParameterSource.ENVIRONMENT else ""
    typed = bool(model) and not env and (source == ParameterSource.COMMANDLINE
                                         or model != project)
    from localm.config import load_config
    remembered = str(load_config().get(f"coder_{provider}_model") or "")
    probe = factory(api_key=saved_key(provider), gate_mode=gate_mode,
                    user_typed_remote=True)
    key = probe.provider_key_source()
    if key is None or key[1] is None:
        return model or remembered or PROVIDERS[provider].default_model
    try:
        chosen, notes = model_catalog.resolve_model(
            provider, check=probe.provider_model_check,
            listing=probe.provider_models, explicit=model if typed else "",
            env=env, project=project, remembered=remembered)
    except model_catalog.ModelUnknown as e:
        if probe_only:
            print_warning(str(e), to_stderr=machine_output)
            return e.model
        if ask and e.remembered:
            for note in (*e.notes, e.line):
                print_warning(note)
            picked = ask_for_model(PROVIDERS[provider], probe,
                                   gate_mode == SessionMode.PRIVACY.value)
            if picked:
                return picked
        print_error(str(e))
        sys.exit(2 if ci else 1)
    for note in notes:
        print_warning(note, to_stderr=machine_output)
    return chosen


def _gate_mode(session_mode):
    """The off-machine gate's mode string for a resolved SessionMode, or None."""
    return getattr(session_mode, "value", session_mode)


def _url_typed_on_command_line() -> bool:
    """True when ``--url`` came from the command line rather than the
    ``LOCALCODER_URL`` environment variable or a default."""
    from click.core import ParameterSource
    ctx = click.get_current_context(silent=True)
    return (ctx is not None
            and ctx.get_parameter_source("url") == ParameterSource.COMMANDLINE)


def _attach_credential(api_key: str, explicit: bool, instance_token) -> str:
    """The bearer credential a coder run sends to a discovered localm server,
    for the model switch and every chat request alike: *api_key* when the user
    gave one (*explicit*: ``--api-key`` or ``$LOCALM_API_KEY``), otherwise
    ``auth.resolve_bearer_token(instance_token)`` (the owner key when one is
    configured, else the instance's attach token in open mode), else
    *api_key*."""
    if explicit:
        return api_key
    from localm.auth import resolve_bearer_token
    return resolve_bearer_token(instance_token) or api_key


def _serve_on_attached(base_url: str, token, model: str, *, machine_output: bool,
                       starting: bool = False) -> str:
    """Make the localm server at *base_url* (its ``/v1`` root) answer with
    *model* through server_switch.serve_requested_model (the same model is
    reused, another one is loaded through the server's load route). Returns the
    name to address the model by: the name the server reports, or *model* when
    the server was not switched, after a warning naming the reason (requests
    name *model*, so the server loads it on the first one or answers with why
    it cannot). Lines go to stderr when *machine_output* is set."""
    from rich.markup import escape

    from localm.inference.server_switch import serve_requested_model

    def _say(line: str) -> None:
        if machine_output:
            click.echo(line, err=True)
        else:
            console.print(f"[dim]{escape(line)}[/dim]")

    served = serve_requested_model(base_url, token, model, starting=starting,
                                   say=_say)
    if served.name is not None:
        return served.name
    print_warning(f"{served.note} Requests name {model}, so the server loads it "
                  f"when the first one is sent, or answers with why it cannot.",
                  to_stderr=machine_output)
    return model


def _apply_backend_pin(backend, pin_model: bool) -> None:
    """Set *backend*'s model pin and required capability. A backend attached
    to the localm of another project folder is always pinned: a request must
    never make that instance load another model."""
    if hasattr(backend, "model_pinned"):
        backend.model_pinned = bool(pin_model) or bool(
            getattr(backend, "attached_to_other_folder", False))
        backend.required_capabilities = ("tool_use",)


def _same_home_peer_with_model(home, work_dir, model: str, api_key: str,
                               explicit: bool, *,
                               unattended: bool = False) -> Optional[dict]:
    """A localm server of this home that serves another project folder than
    *work_dir* and has *model* loaded, as ``{base_url, token, port, root_dir,
    active}``, once the user agreed to use it, or None.

    A candidate is a registry entry whose address this machine holds, whose
    listener this OS user runs and that answers the identity handshake. It is
    first asked for its model list WITHOUT a credential; the credential
    (``_attach_credential``) is built only after the user answered (a run
    outside a terminal is not asked), and is what confirms the model on a
    server that wants one. The server is only read, never switched."""
    import os

    from localm import instances
    from localm.bindhost import is_own_address, self_connect_host
    from localm.inference.server_switch import (
        active_model_if_requested,
        requested_model_state,
    )
    from localm.peer_routing import peer_listener_is_ours

    def _same(a, b) -> bool:
        return os.path.normcase(os.path.realpath(str(a))) == \
            os.path.normcase(os.path.realpath(str(b)))

    try:
        own_root = instances.resolve_root_dir(start=str(work_dir))
        entries = sorted(instances.list_entries(home),
                         key=lambda e: str(e.get("started") or ""))
    except Exception:
        return None
    for entry in entries:
        root = str(entry.get("root_dir") or "")
        if not root or _same(root, own_root):
            continue
        try:
            if not is_own_address(self_connect_host(entry.get("host"))):
                continue
            if not peer_listener_is_ours(entry.get("host"), entry.get("port")):
                continue
            if not instances.default_probe(entry):
                continue
        except Exception:
            continue
        base_url = instances.attach_url(entry).rstrip("/") + "/v1"
        state, active = requested_model_state(base_url, None, model)
        if state in ("other", "empty"):
            continue
        peer = {"base_url": base_url, "token": None, "port": entry.get("port"),
                "root_dir": root, "active": active}
        if not _attach_to_peer_decision(peer, model, unattended=unattended):
            return None
        token = _attach_credential(api_key, explicit, entry.get("token"))
        found = active_model_if_requested(base_url, token, model)
        if found is None:
            continue
        return {**peer, "token": token, "active": found}
    return None


def _attach_to_peer_decision(peer: dict, model: str, *,
                             unattended: bool) -> bool:
    """Whether this run uses *peer* (see ``_same_home_peer_with_model``)
    instead of starting a server that loads its own copy. Asked in a terminal
    (Yes is the default); outside one the same model is used, as the offer's
    default. *peer*'s ``active`` is None when the server would not list its
    model without a credential."""
    interactive = terminal_answers() and not unattended
    if not interactive:
        return True
    where = f"{peer['root_dir']} (port {peer['port']})"
    has = (f"already has {peer['active']} loaded" if peer.get("active")
           else f"is running; use it if it has {model} loaded")
    return click.confirm(
        f"A localm for {where} {has}. Use it instead of loading a second "
        "copy? Its model stays loaded; this run asks it for no larger window "
        "than a request needs.", default=True)


def _starting_server_line(home, work_dir) -> str:
    """The line printed before a server is started for *work_dir*: names each
    localm server already running (its project folder and port), since the new
    one loads its own model beside them; says no server runs when none does."""
    from rich.markup import escape

    from localm import instances
    try:
        running = [e for e in instances.snapshot(home, reap=False)
                   if e.get("alive")]
    except Exception:
        running = []
    if not running:
        return "[dim]No server running. Starting one in the background...[/dim]"
    named = ", ".join(
        f"{escape(str(e.get('root_dir') or '?'))} (port {e.get('port')})"
        for e in running[:3])
    more = f" and {len(running) - 3} more" if len(running) > 3 else ""
    which = ("A localm is running for" if len(running) == 1
             else f"{len(running)} localm servers are running for")
    return (f"[dim]{which} {named}{more}; starting a separate one for "
            f"{escape(str(work_dir))} in the background...[/dim]")


def _stop_started_server(launch_tag: str, machine_output: bool) -> None:
    """Stop the server this run started under *launch_tag* (a ``--new`` run) through
    its own ``POST /v1/server/shutdown`` and wait for its process to end. Finds
    it by the registry entry carrying the tag; nothing else is touched. A server
    that does not stop gets a warning naming its port and ``localm stop`` id."""
    import time

    from localm import instances, tls
    from localm.auth import resolve_bearer_headers
    from localm.bindhost import is_own_address, self_connect_host
    from localm.config import home_dir
    from localm.loopback_http import local_request
    try:
        mine = [e for e in instances.list_entries(home_dir())
                if e.get("launch_tag") == launch_tag]
    except Exception:
        mine = []
    for entry in mine:
        if instances.entry_process_state(entry)[0] == "gone":
            continue
        url = instances.attach_url(entry).rstrip("/")
        stopped = False
        try:
            if not is_own_address(self_connect_host(entry.get("host"))):
                raise requests.ConnectionError(
                    f"registry host {entry.get('host')!r} is not an address "
                    "this machine holds")
            resp = local_request(
                "POST", f"{url}/v1/server/shutdown", timeout=5,
                headers=resolve_bearer_headers(entry.get("token")),
                verify=tls.requests_verify(url))
            if resp.status_code == 200:
                deadline = time.monotonic() + instances.shutdown_wait(resp)
                while time.monotonic() < deadline and not stopped:
                    if instances.pid_alive(int(entry.get("pid") or -1)):
                        time.sleep(0.25)
                    else:
                        stopped = True
        except requests.RequestException:
            pass
        if not stopped:
            print_warning(
                f"The server this run started on port {entry.get('port')} did "
                f"not stop and is still running. Stop it with: localm stop "
                f"{str(entry.get('instance_id', ''))[:8]}",
                to_stderr=machine_output)


def _build_backend(provider, url, model, api_key, native_tools, port, no_server,
                   force_new, work_dir, ci, probe_only=False, machine_output=False,
                   session_mode=None, check_registered=True, ask_model=False):
    """Build the LLM backend for the chosen provider / explicit URL / offline path.
    Returns backend. Split out of main; exits
    (2 under --ci, else 1) on a missing required option or a failed server start.

    ``probe_only`` attaches to a localm server already running for the project
    when there is one and otherwise points at the default (or ``port``) address
    WITHOUT starting a server, so the caller can report whether it answers.

    ``machine_output`` is True for a ``--output-format json|jsonl`` run, whose
    stdout carries only the result document or the event lines.

    A provider flag or a ``--url`` typed on the command line passes the
    off-machine gate's "user typed it" override; ``LOCALCODER_URL`` does not,
    so privacy mode refuses it. *session_mode* is the session's resolved mode
    (None resolves the ambient coder mode). *ask_model* is True when a person at
    the terminal can be asked for a model."""
    try:
        return _build_backend_gated(
            provider, url, model, api_key, native_tools, port, no_server,
            force_new, work_dir, ci, probe_only, machine_output, session_mode,
            check_registered, ask_model)
    except (OffMachineModelRefused, NetworkPolicyError) as e:
        print_error(str(e))
        sys.exit(2 if ci else 1)


def _build_backend_gated(provider, url, model, api_key, native_tools, port,
                         no_server, force_new, work_dir, ci, probe_only,
                         machine_output, session_mode, check_registered=True,
                         ask_model=False):
    # Live-attribute access so a test patching cli.make_localm_backend is honoured.
    make_localm_backend = _cli.make_localm_backend

    # Whether the caller actually chose *api_key* (a real -k/--api-key or
    # $LOCALM_API_KEY) rather than it sitting at its literal placeholder default
    # "localm". ENVIRONMENT counts as explicit, not just COMMANDLINE. An unset
    # --api-key must never override an explicit user choice, and must never be
    # sent as-is to a keyed server.
    from click.core import ParameterSource
    _api_key_explicit = (
        click.get_current_context().get_parameter_source("api_key")
        != ParameterSource.DEFAULT)

    if provider in PROVIDERS:
        # The provider's own API, with the saved key (else its env variable).
        factory = (make_openai_backend if provider == "openai"
                   else make_anthropic_backend)
        model = _provider_model(provider, factory, model, work_dir,
                                _gate_mode(session_mode), ci, probe_only,
                                machine_output, ask_model)
        backend = factory(
            model=model, api_key=saved_key(provider),
            gate_mode=_gate_mode(session_mode), user_typed_remote=True)
        if not probe_only:
            try:
                backend.require_key()
            except CoderAuthError as e:
                # At a terminal the first request asks for a key instead.
                import os
                from localm.bugreport import stdin_is_interactive
                if ci or os.environ.get("CI") or not stdin_is_interactive():
                    print_error(str(e))
                    sys.exit(2 if ci else 1)

    elif url:
        # Explicit URL - no server management
        if not model:
            print_error("--url requires --model")
            sys.exit(2 if ci else 1)
        backend = HTTPBackend(
            url.rstrip("/"), model, api_key=api_key, native_tools=native_tools,
            gate_mode=_gate_mode(session_mode),
            user_typed_remote=_url_typed_on_command_line())
        backend.assume_ctx_window = True

    else:
        # Offline path - localm backend
        if not model:
            print_error(
                "Specify a model with --model, e.g.:\n"
                "  localcoder --model gemma4-4b\n"
                "Run `localm list` to see registered models."
            )
            sys.exit(2 if ci else 1)
        refusal = _unregistered_model_message(model, work_dir) if check_registered else None
        if refusal:
            print_error(refusal)
            sys.exit(2 if ci else 1)

        # Attach to the localm already running for this project dir instead of
        # starting a second server that loads its own model. The credential
        # resolution just below authenticates the attach.
        attached = None
        if not (force_new or no_server):
            _root = str(work_dir)
            try:
                from localm import instances
                from localm.config import home_dir
                _root = instances.resolve_root_dir(start=str(work_dir))
                _tgt = instances.attach_target(home_dir(), _root)
            except Exception:
                _tgt = None
            from localm.peer_routing import attach_target_if_ours
            _tgt = attach_target_if_ours(_tgt)
            if _tgt:
                attach_key = _attach_credential(api_key, _api_key_explicit,
                                                _tgt.get("token"))
                served = model if probe_only else _serve_on_attached(
                    _tgt["base_url"], attach_key, model, machine_output=machine_output)
                attached = HTTPBackend(_tgt["base_url"], served, api_key=attach_key,
                                       native_tools=native_tools,
                                       localm_server=True)   # discovered localm instance
                if not machine_output:
                    from rich.markup import escape
                    _how = ("sharing its loaded model" if probe_only
                            else f"answering with {escape(served)}")
                    console.print(
                        f"[dim]Using the localm already running for[/dim] "
                        f"[cyan]{_root}[/cyan] [dim](port {_tgt['port']}, "
                        f"api server) - {_how}.[/dim]")

        if attached is None and not (force_new or no_server or probe_only):
            from localm.config import home_dir
            peer = _same_home_peer_with_model(
                home_dir(), work_dir, model, api_key, _api_key_explicit,
                unattended=machine_output or ci)
            if peer:
                attached = HTTPBackend(peer["base_url"], peer["active"],
                                       api_key=peer["token"],
                                       native_tools=native_tools,
                                       localm_server=True)
                cast(Any, attached).AGENT_CONTEXT_RESERVE = None
                attached.model_pinned = True
                cast(Any, attached).attached_to_other_folder = True
                line = (f"Using the localm already running for {peer['root_dir']} "
                        f"(port {peer['port']}), which has {peer['active']} "
                        f"loaded; this project's files stay in {work_dir}.")
                if machine_output:
                    click.echo(line, err=True)
                else:
                    from rich.markup import escape
                    console.print(f"[dim]{escape(line)}[/dim]")

        if attached is not None:
            backend = attached
        else:
            if no_server or probe_only:
                srv_port = port or 8642
                # api_key's click default is the literal placeholder "localm"
                # (always truthy), so forwarding it as-is would short-circuit
                # make_localm_backend's own env/auth.key resolution. Forward "",
                # its own nothing-explicit sentinel, when the user gave no real key.
                attach_key = api_key if _api_key_explicit else ""
                backend = make_localm_backend(model, port=srv_port, api_key=attach_key)
            else:
                import subprocess
                import time
                from localm import instances
                from localm.config import PortInUseError, home_dir, pick_port

                console.print(_starting_server_line(home_dir(), work_dir))

                # An explicit --port that is already busy is refused by localm gui
                # in its OWN console, which this process never reads, so check up
                # front and surface the real reason here instead of waiting out the
                # attach timeout below.
                if port:
                    try:
                        pick_port(port, host="127.0.0.1")
                    except PortInUseError as exc:
                        print_error(f"Port {exc.port} is already in use. "
                                    "Free it, or choose another with -p/--port.")
                        sys.exit(2 if ci else 1)

                from localm import selfcmd
                cmd = selfcmd.argv("gui", "--no-browser", "--api-mode")
                if model:
                    cmd.append(model)
                    cmd.extend(["--context-reserve",
                                str(_AGENT_CONTEXT_RESERVE)])
                else:
                    cmd.append("--no-model")
                if port:
                    cmd.extend(["-p", str(port)])
                # --new: the child starts its own server even while another one
                # serves this project. The child records launch_tag in its
                # registry entry, and the wait below attaches only to the entry
                # carrying that tag (and never to one registered before the spawn).
                preexisting_ids: frozenset = frozenset()
                launch_tag = None
                if force_new:
                    cmd.append("--new")
                    preexisting_ids = frozenset(
                        e.get("instance_id") for e in instances.list_entries(home_dir())
                        if e.get("instance_id"))
                    launch_tag = instances.new_launch_tag()

                import os
                kwargs = {}
                # The server registers itself against ITS OWN working directory,
                # and the attach below looks for an instance registered against
                # work_dir. Without this the server inherits this process's
                # directory instead, registers there, and the attach can never
                # match - which is every run started with --cwd, including the
                # launcher's coder mode.
                kwargs["cwd"] = str(work_dir)
                env = os.environ.copy()
                env["LOCALM_OWN_CONSOLE"] = "1"
                env.pop(instances.LAUNCH_TAG_ENV, None)
                if launch_tag:
                    env[instances.LAUNCH_TAG_ENV] = launch_tag
                kwargs["env"] = env
                # A HEADLESS caller (stdin is not a TTY) has no desktop for a new
                # console window, so the child's output goes to a LOG FILE: a PIPE
                # would deadlock a long-lived server once the OS buffer fills with
                # its normal request logging, a file cannot. The tail is read back
                # on an early exit. On Windows every run takes this path: a console
                # window of the server's own cannot be hidden again under Windows
                # Terminal.
                headless = _captures_child_output(
                    sys.stdin.isatty(), sys.stdout.isatty(), sys.platform,
                    machine_output)
                child_log_path = None
                child_log = None
                if headless:
                    child_log, child_log_path = _open_autostart_log()
                    kwargs["stdout"] = child_log
                    kwargs["stderr"] = subprocess.STDOUT
                    if sys.platform == "win32":
                        # Hidden console, no window; a fresh process group so the
                        # server outlives this CLI, mirroring start_new_session on
                        # POSIX.
                        kwargs["creationflags"] = (
                            subprocess.CREATE_NO_WINDOW
                            | subprocess.CREATE_NEW_PROCESS_GROUP)
                    else:
                        kwargs["start_new_session"] = True
                else:
                    kwargs["start_new_session"] = True

                def _child_log_tail(limit: int = 2000) -> str:
                    """Best-effort tail of the captured child output; '' when
                    nothing was captured (TTY mode, or the child wrote nothing
                    before dying). Read failures are non-fatal by design: the
                    log is diagnostic garnish on an error path that already
                    reports the exit code either way."""
                    if not child_log_path:
                        return ""
                    try:
                        with open(child_log_path, encoding="utf-8",
                                  errors="replace") as f:
                            return f.read()[-limit:].strip()
                    except OSError:
                        return ""

                try:
                    try:
                        proc = subprocess.Popen(cmd, **kwargs)
                    finally:
                        if child_log is not None:
                            # The child holds its own handle from here; closing
                            # ours flushes anything buffered before the
                            # early-exit read below.
                            child_log.close()
                    if launch_tag:
                        click.get_current_context().call_on_close(
                            lambda: _stop_started_server(launch_tag, machine_output))
                    from ..display import ActivitySpinner
                    _tgt = None
                    with ActivitySpinner("Waiting for localm server to start..."):
                        for _ in range(40):
                            time.sleep(0.5)
                            if proc.poll() is not None:
                                break
                            _root = instances.resolve_root_dir(start=str(work_dir))
                            if launch_tag:
                                _tgt = instances.attach_target(
                                    home_dir(), _root, exclude_ids=preexisting_ids,
                                    launch_tag=launch_tag)
                            else:
                                _tgt = instances.attach_target(
                                    home_dir(), _root, exclude_ids=preexisting_ids)
                            if _tgt:
                                break
                    if _tgt:
                        _discard_autostart_log(child_log_path)
                        attach_key = _attach_credential(
                            api_key, _api_key_explicit, _tgt.get("token"))
                        served = _serve_on_attached(
                            _tgt["base_url"], attach_key, model,
                            machine_output=machine_output, starting=True)
                        backend = HTTPBackend(_tgt["base_url"], served, api_key=attach_key,
                                              native_tools=native_tools,
                                              localm_server=True)
                        from localm.console import show_url
                        console.print(f"[dim]connected to newly started server at "
                                      f"{show_url(_tgt['base_url'])}[/dim]")
                    elif proc.poll() is not None:
                        tail = _child_log_tail()
                        _discard_autostart_log(child_log_path)
                        if tail:
                            detail = f" Its output:\n{tail}"
                        elif headless:
                            detail = ""
                        else:
                            detail = (" Its console window closed when it exited. "
                                      "To see why, run it in this terminal: localm "
                                      + " ".join(cmd[3:]))
                        print_error(
                            f"The auto-started server exited immediately (exit code "
                            f"{proc.returncode}) instead of starting.{detail}"
                        )
                        sys.exit(2 if ci else 1)
                    else:
                        hint = ""
                        if child_log_path:
                            if _keep_autostart_log_on_timeout(session_mode):
                                hint = f" Its output log: {child_log_path}"
                            elif _discard_autostart_log(child_log_path):
                                hint = (" Its output log was not kept (privacy "
                                        "mode; turn on keep diagnostics to "
                                        "keep it).")
                        print_error(
                            f"Failed to attach to the auto-started server.{hint}")
                        sys.exit(2 if ci else 1)
                except Exception as e:
                    _discard_autostart_log(child_log_path)
                    print_error(f"Failed to start server: {e}")
                    sys.exit(2 if ci else 1)

    return backend


def _job_host(backend, provider, *, own_server: bool = False):
    """Where this run's background shell jobs live: the localm server on this
    machine that *backend* talks to (``jobs_remote.RemoteJobs``), else this
    process, where they stop when the run ends. With *own_server* (``--new``)
    the run stops that server when it ends, so no job can be kept."""
    from ..jobctl import LocalJobs
    from ..jobs_remote import for_backend
    remote = for_backend(backend)
    if remote is not None:
        if own_server:
            remote.keeps = False
            remote.why = ("This run started its own localm server (--new), which "
                          "stops when the run ends")
        return remote
    if provider in ("openai", "anthropic"):
        why = "This run talks to an online model, not a localm server"
    else:
        why = "This run is not attached to a localm server on this machine"
    return LocalJobs(keeps=False, why=why)


def _backend_url(backend) -> str:
    """The address *backend* sends its requests to, for an error message."""
    from localm.console import show_url
    return show_url(str(getattr(backend, "_base_url", "") or "the configured address"))


def _unreachable_line(backend, error: requests.ConnectionError) -> str:
    """What to say when *backend*'s address did not answer: for a provider, its
    name, what failed and to check the internet connection; for any other
    server, its address and how to reach or start one."""
    base_url = str(getattr(backend, "_base_url", "") or "")
    provider = providers.by_base_url(base_url)
    if provider is None:
        return (f"No model server answers at {_backend_url(backend)} ({error}). "
                "Check that it is running and the address and port are right, "
                "or run without --no-server so the coder starts one.")
    host = urlsplit(base_url).hostname
    cause = error.args[0] if error.args else None
    why = (f"the name {host} was not found"
           if isinstance(getattr(cause, "reason", None), NameResolutionError)
           else f"no connection to {host}")
    from localm.debuglog import logger
    logger.debug("coder: %s not reached: %s", provider.label, type(cause).__name__)
    return (f"Could not reach {provider.label}: {why}. "
            "Check the internet connection.")


def console_main() -> None:
    """The ``localcoder`` console-script entry point (pyproject [project.scripts]).

    Guards that this is inside the project venv, then runs the coder command. Kept
    SEPARATE from ``main`` so the ``localm coder`` route and the test suite invoke
    the command directly, without the venv gate; only a stray global ``localcoder``
    (a separate ``pip install``) hits it."""
    from localm._venvguard import require_venv
    require_venv()
    from localm._mp_spawn import prepare_localm_process
    prepare_localm_process("localcoder")
    cast(click.Command, main).main(windows_expand_args=False)
