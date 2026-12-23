# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether localm may run a project's own checks: its test command, its tests
and its linters.

The person answers once per folder, and the answer covers checks added later. It
is kept in the trust store (hook_trust.checks_answer) or for the session on its
top agent (``checks_session``). A session in which someone can answer has a
``checks_asker`` on its top agent: a callable ``names -> (run, keep)``, or None
when the question ended without an answer.

Never asked about: a command the person typed for this folder
(``typed_verify``), the ``verify`` of the folder's own trusted
``.localcoder/config.toml``, and a linter that is no program of the project. A
no covers all of these except the typed command."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .hook_trust import (
    TrustStoreUnreadable, checks_answer, config_key, forget_checks, remember_checks)

DECLINED = "Not checked: you said no to this project's checks (/verify ask to be asked again)."
NOT_ASKED = "Not checked: nobody has said yes to this project's checks yet."
AGAIN = "LocaLM will ask again before it runs this project's checks."
MODEL_NOTE = ("The user said no to running this project's own tests and linters: "
              "do not run them unless the user asks for it.")
_TEST_COMMAND = "the project's test command"
_RUNS_TESTS = frozenset({"npm", "yarn", "pnpm", "bun", "cargo", "go", "dotnet", "mvn",
                         "gradle", "meson", "make"})


class Refusal(str):
    """Why a check does not run, as the whole line to show the person. *code*
    is ``checks_declined`` for a no, else ""."""

    @property
    def code(self) -> str:
        return "checks_declined" if self == DECLINED else ""


def check_name(command) -> str:
    """The short name of a test *command*: a typed or configured one is its own
    text, a detected one is named after its program."""
    from .hooks import display_safe
    if isinstance(command, str):
        return display_safe(command)[:200]
    words = [str(part) for part in command]
    if "-m" in words[:-1]:
        return display_safe(words[words.index("-m") + 1])
    stem = Path(words[0]).stem.lower() if words else ""
    stem = {"mvnw": "mvn", "gradlew": "gradle"}.get(stem, stem)
    if stem in _RUNS_TESTS:
        return f"{stem} test"
    return "ctest" if stem in ("ctest", "cmake") else _TEST_COMMAND


def folder_checks(cwd: Path, command) -> list[str]:
    """The names of the checks localm would run in *cwd*: *command*, or without
    one the runner of each kind of test file there, and the project's linters.
    Starts no program of the project."""
    from .predone_checks import project_linters
    from .session_tests import runners_of
    tests = [command] if command is not None else runners_of(cwd)
    return list(dict.fromkeys([*map(check_name, tests), *project_linters(cwd)]))


def _typed(agent) -> bool:
    return agent.typed_verify is not None and agent.verify_cmd == agent.typed_verify


def _own_config(agent) -> bool:
    """Whether the verify command is the one the folder's own trusted
    .localcoder/config.toml names."""
    from .project_config import (
        ProjectConfigUnreadable, find_project_config, load_project_config)
    folder = Path(agent.checks_folder).resolve()
    try:
        config = find_project_config(folder)
        return (isinstance(agent.verify_cmd, str) and config is not None
                and Path(config).resolve().parent.parent == folder
                and load_project_config(folder).get("verify") == agent.verify_cmd)
    except ProjectConfigUnreadable:
        return False


def names(agent) -> list[str]:
    """The checks a question about *agent*'s folder lists; empty when none of
    them needs an answer."""
    if agent.verify_off or agent.restricted:
        return []
    if not _typed(agent):
        listed = folder_checks(agent.cwd, agent.verify_cmd)
        return [] if len(listed) == 1 and _own_config(agent) else listed
    from .predone_checks import project_linters
    return project_linters(agent.cwd)


def answer(agent) -> Optional[bool]:
    """The person's answer for *agent*'s folder: this session's, then the kept
    one, else None. Raises TrustStoreUnreadable."""
    session = agent._root_agent().checks_session.get(config_key(agent.checks_folder))
    return checks_answer(agent.checks_folder) if session is None else session


def declined(agent) -> bool:
    """Whether the person said no to the checks of *agent*'s folder. False when
    the kept answers cannot be read."""
    try:
        return answer(agent) is False
    except TrustStoreUnreadable:
        return False


def model_may_not_run(agent) -> bool:
    """Whether the model must not be asked to run the project's tests: the
    person said no to them and typed no command of their own."""
    return declined(agent) and not _typed(agent)


def _standing(agent, typed: bool) -> str:
    """How a check of *agent* stands: ``refused`` (run_shell is disabled while
    files are written unasked), ``no``, ``yes``, ``each`` (every run is asked
    about), ``nobody`` (no one can be asked) or ``open``. Raises
    TrustStoreUnreadable."""
    from . import agent as _agent
    from .agent.constants import confirm_forced
    gate = agent._hook_run_gate()
    if gate == "refuse":
        return "refused"
    said = None if typed else answer(agent)
    if said is False:
        return "no"
    root = agent._root_agent()
    own = root._plan_autorun_saved[0] if root._plan_autorun_saved else root.auto_approve
    forced = confirm_forced(agent.always_confirm, "run_shell",
                            _agent.TOOL_REGISTRY.get("run_shell"))
    if own and agent.auto_approve and not forced:
        return "yes"
    if forced and gate == "confirm":
        return "each"
    if typed:
        return "yes"
    if root.checks_asker is None:
        return "nobody"
    return "yes" if said else "open"


def _nobody_line(agent) -> str:
    from .verify import command_text
    if agent.verify_cmd is None:
        return NOT_ASKED
    command = check_name(agent.verify_cmd)
    if command == _TEST_COMMAND:
        command = command_text(agent.verify_cmd)
    return (f"Check found: `{command}`. Not run: LocaLM asks about it only when you type in "
            f'the terminal yourself. Use --verify "{command}" to run it, or --yes to allow '
            "everything.")


def _unreadable_line(error) -> str:
    return (f"Your saved answers about project checks could not be read ({error}), so the "
            "checks were not run. Repair or delete the file; deleting also forgets trusted "
            ".localcoder folders.")


def refusal(agent, check: str, label: str, interactive: bool) -> Optional[str]:
    """None when *check* (``verify``, ``tests`` or ``lint``) of *agent* may run
    now, else why it does not. Asks the person when their answer is missing."""
    from .predone_checks import project_linters
    try:
        standing = _standing(agent, check == "verify" and _typed(agent))
    except TrustStoreUnreadable as e:
        return Refusal(_unreadable_line(e))
    if standing == "yes":
        return None
    if standing in ("refused", "each"):
        return agent._run_refusal(label, interactive)
    if standing == "no":
        return Refusal(DECLINED)
    if (check == "verify" and _own_config(agent)
            or check == "lint" and not project_linters(agent.cwd)):
        return None
    if standing == "nobody":
        return Refusal(_nobody_line(agent))
    if agent.parent is None:
        ask(agent)
        said = answer(agent)
        if said is not None:
            return None if said else Refusal(DECLINED)
    return Refusal(NOT_ASKED)


def unanswered_checks(folder: Path, typed: bool, configured: bool) -> list[str]:
    """The checks of *folder* the question about its .localcoder files lists
    before a session exists: none when the person answered already. Without the
    test command when they *typed* one or the project's config names it
    (*configured*)."""
    from .predone_checks import project_linters
    from .verify import detect_verify_command
    if checks_answer(folder) is not None:
        return []
    if typed or configured:
        return project_linters(folder)
    return folder_checks(folder, detect_verify_command(folder))


def goal_refusal(agent, command) -> str:
    """Why goal mode may not run the detected *command* in *agent*'s folder, ""
    when it may. Asks the person when their answer is missing."""
    agent.checks_unanswered = False
    own = command == agent.verify_cmd and _own_config(agent)
    try:
        if _standing(agent, False) == "open" and not own:
            ask(agent, [check_name(command)])
        standing = _standing(agent, False)
    except TrustStoreUnreadable as e:
        return _unreadable_line(e)
    if standing == "no":
        return (f"Goal mode stays off: you said no to `{check_name(command)}` in this folder "
                "(/verify ask to be asked again).")
    return NOT_ASKED if standing in ("open", "nobody") and not own else ""


def ask(agent, listed: Optional[list[str]] = None) -> None:
    """Ask about the checks of *agent*'s folder, naming those *listed* (default:
    ``names``), and keep the answer. A question that ended without one is not
    repeated in the same task."""
    from .display import consume_prompt_ended
    if agent.checks_unanswered or agent.stop_pending:
        return
    consume_prompt_ended()
    with agent.counted_question():
        said = agent.checks_asker(names(agent) or listed or [_TEST_COMMAND])
    ended = consume_prompt_ended()
    if ended:
        agent._stop_for_prompt_end(ended)
    if said is None:
        agent.checks_unanswered = True
    else:
        settle(agent, *said)


def ask_early(agent, due: bool) -> None:
    """With *due*, ask before the first check runs, while the person is still
    there: only for the session's own agent, when its folder has checks that
    need an answer and there is none."""
    if (not due or agent.parent is not None or agent.checks_asker is None
            or not agent._predone_checks_apply()):
        return
    try:
        if _standing(agent, False) == "open" and names(agent):
            ask(agent)
    except TrustStoreUnreadable:
        return


def settle(agent, run: bool, keep: bool) -> None:
    """Record the person's answer for *agent*'s folder: kept with *keep*, else
    for this session. One that cannot be kept holds for this session, and that is
    said."""
    from .agent import print_warning
    session, key = agent.checks_session, config_key(agent.checks_folder)
    session[key] = run
    if keep:
        try:
            remember_checks(agent.checks_folder, run)
            session.pop(key, None)
        except (OSError, TrustStoreUnreadable) as e:
            line = f"Your answer holds for this session only: it could not be saved ({e})."
            print_warning(line)
            agent._emit("info", text=line)
    if not run:
        agent._rebuild_system_prompt()


def ask_again(agent) -> None:
    """Forget the answer for *agent*'s folder, this session's and the kept one.
    Raises OSError or TrustStoreUnreadable when the kept one could not be
    removed; nothing is forgotten then."""
    forget_checks(agent.checks_folder)
    agent.checks_session.pop(config_key(agent.checks_folder), None)
    agent.checks_unanswered = False
    agent._rebuild_system_prompt()


def follow_folder(agent) -> None:
    """After *agent* moved to another folder: the answer of that folder counts,
    its check is detected, and a typed check and goal mode are dropped."""
    from .verify import detect_verify_command
    agent.checks_folder = agent.cwd
    agent.typed_verify = agent.goal_cmd = None
    if not (agent.verify_off or agent.restricted):
        agent.verify_cmd = detect_verify_command(agent.cwd, agent.language_context)


def status_line(agent) -> str:
    """What happens with the session's check command, in one line; "" without
    one."""
    if agent.verify_cmd is None:
        return ""
    from .verify import command_text
    name = check_name(agent.verify_cmd)
    try:
        standing = _standing(agent, _typed(agent))
    except TrustStoreUnreadable as e:
        return _unreadable_line(e)
    if standing == "no":
        return (f"Check found: `{name}`. Not run: you said no to this project's checks "
                "(/verify ask to be asked again).")
    if standing in ("nobody", "open") and not _own_config(agent):
        return (_nobody_line(agent) if standing == "nobody" else
                f"Check found: `{name}`. LocaLM asks before it runs it here for the first time.")
    return (f"Verification: `{command_text(agent.verify_cmd)}` must exit 0 before a turn that "
            "changed files finishes (/verify off to disable).")
