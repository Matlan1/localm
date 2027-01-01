# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether localm may run a project's own checks: its test command, its tests
and its linters.

One answer per folder covers all of them, checks added later included, except a
command the person typed for the folder (``typed_verify``). It is kept in the
trust store (hook_trust.checks_answer) or for the session on its top agent
(``checks_session``). ``checks_asker`` on the top agent asks: a callable
``names -> (run, keep)``, or None when the question ended without an answer.
Its *names* may end in :class:`Download` lines. A download of ``dotnet build``
is covered by the answer whose question named it (:func:`download_refusal`)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import languages
from .testcalls import started
from .tools.shell import extra_words
from .hook_trust import (
    TrustStoreUnreadable, checks_answer, checks_sdks, config_key, forget_checks, remember_checks)

DECLINED = "Not checked: you declined this project's checks (/verify ask to be asked again)."
NOT_ASKED = "Not checked: nobody has said yes to this project's checks yet."
NOBODY = ("Not checked: LocaLM asks about this project's checks only when you type in the "
          "terminal yourself. Use --yes to allow everything.")
AGAIN = "LocaLM will ask again before it runs this project's checks."
MODEL_NOTE = ("The user said no to running this project's own tests and linters: "
              "do not run them unless the user asks for it.")
_TEST_COMMAND = "the project's test command"
# Program -> the test tool it starts.
_PROGRAMS = {program: tool for tool in languages.TEST_TOOLS for program in tool.programs}


class Refusal(str):
    """Why a check does not run, as the whole line to show the person."""


class NoRunOrder(str):
    """The words with which the person's own request forbids to run anything."""


class Download(str):
    """A line of the question that says what a check downloads first. ``sdks`` names them and
    ``own_sources`` is True when they come from the project's package sources, else from nuget.org."""

    sdks = ""
    own_sources = False


def downloads(cwd: Path, files=()) -> list[str]:
    """The SDKs that the question about the checks of *cwd* names as downloads: those ``dotnet build`` would first
    fetch, for the changed *files* too, while the network mode is ``ask``."""
    from localm.netpolicy import network_mode

    from .predone_checks import project_linters, sdks_to_fetch
    if network_mode() != "ask" or "dotnet build" not in project_linters(cwd, files):
        return []
    return sdks_to_fetch(cwd, files)


def download_lines(cwd: Path, files=()) -> list[str]:
    """The :class:`Download` line of the question about the checks of *cwd*, when there is one."""
    from .hooks import display_safe
    from .predone_checks import sdk_source
    sdks = downloads(cwd, files)
    if not sdks:
        return []
    source = sdk_source(Path(cwd))
    line = Download(display_safe(f"dotnet build first downloads the SDK {', '.join(sdks)} from {source}."))
    line.sdks, line.own_sources = display_safe(", ".join(sdks)), source != "nuget.org"
    return [line]


def download_refusal(agent, sdks: list[str]) -> str:
    """Why ``dotnet build`` may not first download *sdks*, "" when it may: the network mode is ``allow``, or
    somebody can be asked and the question they said yes to named each of them."""
    from localm.netpolicy import network_mode
    mode = network_mode()
    if mode == "allow":
        return ""
    why = f"it would have to download {sdks[0]} first"
    if mode == "off":
        from localm.config import net_off_lead
        return net_off_lead(f"{sdks[0]} was not downloaded")
    root = agent._root_agent()
    if root.checks_asker is None:
        return why
    key = config_key(agent.checks_folder)
    try:
        named = root.checks_sdks.get(key, []) if key in root.checks_session else checks_sdks(agent.checks_folder)
        if set(sdks) <= set(named):
            return ""
        return f"{why}, which your yes to this project's checks did not name" if answer(agent) else why
    except TrustStoreUnreadable:
        return why


# The test tools of scripts as they are named to the person.
_SCRIPT_TOOLS = {"bats": "bats", "pester": "Pester"}


def check_name(command) -> str:
    """The text of a *command* the person wrote, else a name after the program that a list, or a command localm found for PHP or Ruby, starts."""
    from .hooks import display_safe
    from .testresults import test_program
    from .verify import FoundCommand
    if isinstance(command, str) and not (isinstance(command, FoundCommand) and any(tool.by_path and tool.called == test_program(command) for tool in languages.TEST_TOOLS)):
        return display_safe(command)
    words = [str(part) for part in (extra_words(command.rpartition(" && ")[2]) if isinstance(command, str) else command)]
    if "-m" in words[:-1]:
        return display_safe(words[words.index("-m") + 1])
    if (tool := test_program(words)) in _SCRIPT_TOOLS:
        return _SCRIPT_TOOLS[tool]
    started_by = [str(word) for word in started(words)]
    words = started_by if started_by != words else words
    stem = Path(words[0]).stem.lower() if words else ""
    if stem not in _PROGRAMS:
        return "ctest" if stem == "cmake" else _TEST_COMMAND
    tool = _PROGRAMS[stem]
    if tool.asks == "name" or tool.by_path and words[1:2] not in (["test"], ["spec"]):
        return tool.programs[stem]
    return f"{tool.programs[stem]} {'check' if 'check' in words[1:] else 'test'}"


def folder_checks(cwd: Path, command, linters_only: bool = False, files=()) -> list[str]:
    """The names of the checks localm would run in *cwd*: *command*, or without
    one the runner of each kind of test file there (neither with *linters_only*),
    and the project's linters, those of the parts the changed *files* lie in too. Starts no program of the project."""
    from .predone_checks import project_linters
    from .session_tests import runners_of
    tests = [] if linters_only else [(command, "")] if command is not None else runners_of(cwd)
    names = [check_name(test) + (f" in {own}" if own else "") for test, own in tests]
    return list(dict.fromkeys([*names, *project_linters(cwd, files)]))


def _changed(agent) -> list[str]:
    return [file["path"] for file in agent._written_files(keep_gone=True)]


def _typed(agent, command) -> bool:
    return agent.typed_verify is not None and command == agent.typed_verify


def _own_config(agent, command) -> bool:
    """Whether *command* is the ``verify`` of the folder's own trusted
    .localcoder/config.toml."""
    from .project_config import (
        ProjectConfigUnreadable, find_project_config, load_project_config)
    folder = Path(agent.checks_folder).resolve()
    try:
        config = find_project_config(folder)
        return (isinstance(command, str) and config is not None
                and Path(config).resolve().parent.parent == folder
                and load_project_config(folder).get("verify") == command)
    except ProjectConfigUnreadable:
        return False


def set_by_person(agent, command) -> bool:
    """Whether the person chose *command*: typed it, or set it as ``verify`` in
    the folder's own trusted config."""
    return _typed(agent, command) or _own_config(agent, command)


def names(agent, command) -> list[str]:
    """The checks the question lists: *command*, or the runners of the tests where the person typed it, and the linters;
    empty when none of them needs an answer."""
    typed = _typed(agent, command)
    if typed and not folder_checks(agent.cwd, command, True, _changed(agent)):
        return []
    listed = folder_checks(agent.cwd, None if typed else command, files=_changed(agent))
    return [] if not typed and len(listed) == 1 and _own_config(agent, command) else listed


def answer(agent) -> Optional[bool]:
    """The person's answer for *agent*'s folder: this session's, then the kept
    one, else None. Raises TrustStoreUnreadable."""
    session = agent._root_agent().checks_session.get(config_key(agent.checks_folder))
    return checks_answer(agent.checks_folder) if session is None else session


def declined(agent) -> bool:
    """Whether the person said no. False when the kept answers cannot be read."""
    try:
        return answer(agent) is False
    except TrustStoreUnreadable:
        return False


def verify_declined(agent) -> bool:
    """Whether the person said no and did not type the session's check command."""
    return declined(agent) and not _typed(agent, agent.verify_cmd)


def _asks_every_run(agent) -> bool:
    from . import agent as _agent
    from .agent.constants import confirm_forced
    return confirm_forced(agent.always_confirm, "run_shell",
                          _agent.TOOL_REGISTRY.get("run_shell"))


def _approves_all(agent) -> bool:
    """Whether the person approved everything: --yes or /approve, not an approved
    plan that runs by itself, and run_shell is not asked about every time."""
    root = agent._root_agent()
    own = root._plan_autorun_saved[0] if root._plan_autorun_saved else root.auto_approve
    return own and agent.auto_approve and not _asks_every_run(agent)


def stand(agent, check: str, command=None, may_ask: bool = False) -> tuple[str, str]:
    """``(state, error)`` of *check* in *agent*'s folder: ``verify`` or ``goal``
    (each with its *command*), ``tests`` or ``lint``. The states:

    - ``yes``: it runs. ``no``: the person declined.
    - ``refused``: run_shell is disabled while files are written unasked.
    - ``each``: every run is asked about (never for ``goal``).
    - ``nobody``: no one can be asked. ``open``: there is no answer.
    - ``unreadable``: the kept answers cannot be read, *error* says why.

    With *may_ask* the session's own agent asks instead of returning ``open``."""
    from .predone_checks import project_linters
    gate = agent._hook_run_gate()
    if gate == "refuse":
        return "refused", ""
    typed = check == "verify" and _typed(agent, command)
    try:
        said = None if typed else answer(agent)
    except TrustStoreUnreadable as e:
        return "unreadable", str(e)
    if said is False:
        return "no", ""
    if _approves_all(agent):
        return "yes", ""
    if gate == "confirm" and check != "goal" and _asks_every_run(agent):
        return "each", ""
    if (typed or check in ("verify", "goal") and _own_config(agent, command)
            or check == "lint" and not project_linters(agent.cwd, _changed(agent))):
        return "yes", ""
    if agent._root_agent().checks_asker is None:
        return "nobody", ""
    if said is None and may_ask and agent.parent is None:
        _ask(agent, command, in_task=check != "goal")
        return stand(agent, check, command)
    return ("yes" if said else "open"), ""


def _unreadable(error: str) -> str:
    return (f"Your saved answers about project checks could not be read ({error}), so the "
            "checks were not run. Repair or delete the file; deleting also forgets trusted "
            ".localcoder folders.")


def _nobody(command) -> str:
    return (f"Check found: `{check_name(command)}`. Not run: LocaLM asks about it only when you "
            "type in the terminal yourself. Use --verify to name the command yourself, or --yes "
            "to allow everything.")


def refusal(agent, check: str, label: str, interactive: bool) -> Optional[str]:
    """None when *check* (``verify``, ``tests`` or ``lint``) may run now, else why
    it does not: a Refusal, or the reason of the hook-run gate. Asks the person
    when their answer is missing."""
    command = agent.verify_cmd if agent.verify_cmd is not None else agent.check_at_end() if check == "verify" else None
    command = None if check == "tests" and set_by_person(agent, command) else command
    state, error = stand(agent, check, command, may_ask=True)
    if state == "yes":
        return None
    if state in ("refused", "each"):
        return agent._run_refusal(label, interactive)
    return Refusal({"no": DECLINED, "open": NOT_ASKED, "unreadable": _unreadable(error),
                    "nobody": _nobody(command) if check == "verify" else NOBODY}[state])


def goal_refusal(agent, command) -> str:
    """Why goal mode may not run the detected *command*, "" when it may. Asks the
    person when their answer is missing. For use outside a task."""
    agent.checks_unanswered = False
    state, error = stand(agent, "goal", command, may_ask=True)
    return {"yes": "", "open": NOT_ASKED, "nobody": NOBODY, "unreadable": _unreadable(error),
            "refused": "Goal mode stays off: run_shell is disabled in this session.",
            "no": f"Goal mode stays off: you declined `{check_name(command)}` in this folder "
                  "(/verify ask to be asked again)."}[state]


def tests_said(agent) -> str:
    """Which tests run at the end of a task in place of all that the command LocaLM found would run, and where that is set;
    "" when the command runs."""
    from .which_tests import ALL, FEW_TEST_FILES, NONE
    if agent.verify_cmd is not None and set_by_person(agent, agent.verify_cmd):
        return ""
    value, own = agent.tests_at_end()
    if value == ALL or value != NONE and len(agent._session_tests._own_tests()) <= FEW_TEST_FILES:
        return ""
    return (f"Tests at the end of a task: {'none' if value == NONE else 'those of the changed files'} "
            f"({'set for this project' if own else 'from the settings'}).")


def status_line(agent) -> str:
    """What happens with the session's check command, in one line. *agent* must
    have one."""
    from .verify import command_text
    command = agent.verify_cmd
    name = check_name(command)
    state, error = stand(agent, "verify", command)
    runs = (f"Verification: `{command_text(command)}` must exit 0 before a turn that changed "
            "files finishes (/verify off to disable).")
    if said := tests_said(agent):
        runs = said
    return {"yes": runs, "each": runs, "nobody": _nobody(command),
            "unreadable": _unreadable(error),
            "refused": f"Check found: `{name}`. Not run: run_shell is disabled in this session.",
            "no": f"Check found: `{name}`. Not run: you declined this project's checks "
                  "(/verify ask to be asked again).",
            "open": f"Check found: `{name}`. LocaLM asks before it runs it here for the first "
                    "time."}[state]


def ask_early(agent, due: bool) -> None:
    """With *due*, ask before the first check runs: only when the folder has checks
    that need an answer and there is none, and the request does not forbid to run
    anything."""
    if not due or agent.says_no() or agent.checks_asker is None or not agent._predone_checks_apply():
        return
    if stand(agent, "tests")[0] == "open" and names(agent, agent.verify_cmd):
        stand(agent, "tests", agent.verify_cmd, may_ask=True)


def _ask(agent, command, in_task: bool) -> None:
    """Ask about the folder's checks and record the answer. A question without
    one is not repeated in the same task; an ended prompt ends that task."""
    from .display import PROMPT_EXIT, consume_prompt_ended
    if agent.checks_unanswered or in_task and agent.stop_pending:
        return
    consume_prompt_ended()
    with agent.counted_question():
        said = agent.checks_asker([*(names(agent, command) or [_TEST_COMMAND]),
                                   *download_lines(agent.cwd, _changed(agent))])
    ended = consume_prompt_ended()
    if ended and in_task:
        agent._stop_for_prompt_end(ended)
    elif ended == PROMPT_EXIT:
        agent.quit_requested = True
    if said is None:
        agent.checks_unanswered = True
    else:
        settle(agent, *said)


def settle(agent, run: bool, keep: bool) -> None:
    """Record the person's answer: kept with *keep*, else for this session. One
    that cannot be kept holds for this session, and that is said."""
    from .agent import print_warning
    session, key = agent.checks_session, config_key(agent.checks_folder)
    session[key] = run
    sdks = agent.checks_sdks[key] = downloads(agent.checks_folder, _changed(agent)) if run else []
    if keep:
        try:
            remember_checks(agent.checks_folder, run, sdks)
            session.pop(key, None)
        except (OSError, TrustStoreUnreadable) as e:
            line = f"Your answer holds for this session only: it could not be saved ({e})."
            print_warning(line)
            agent._emit("info", text=line)
    if not run:
        record = agent.__dict__.get("_provider_rec")
        if record is not None:
            record.instruct(MODEL_NOTE)
        agent._rebuild_system_prompt()


def ask_again(agent) -> str:
    """Forget the answer for *agent*'s folder and return the line to show. The
    answer stays when everything is approved or it cannot be removed."""
    if _approves_all(agent):
        return ("Your answer stays: everything is approved in this session, so the checks would "
                "run without a question. Turn that off first (/approve).")
    try:
        forget_checks(agent.checks_folder)
    except (OSError, TrustStoreUnreadable) as e:
        return f"Your saved answer could not be removed ({e}): it still applies."
    agent.checks_session.pop(config_key(agent.checks_folder), None)
    agent.checks_unanswered = False
    agent._rebuild_system_prompt()
    agent._restart_record()
    return AGAIN if agent.checks_asker is not None else NOBODY


def follow_folder(agent) -> None:
    """Take up the folder *agent* is in now: its answer counts and its check is
    detected; a typed check and goal mode are dropped."""
    from localm.debuglog import logger
    from .verify import detect_verify_command
    agent.checks_folder = agent.cwd
    agent.typed_verify = agent.goal_cmd = None
    if agent.verify_off or agent.restricted:
        return
    try:
        agent.verify_cmd = detect_verify_command(agent.cwd, agent.language_context)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("coder: could not detect the check of %s: %s", agent.cwd, e)
        agent.verify_cmd = None
