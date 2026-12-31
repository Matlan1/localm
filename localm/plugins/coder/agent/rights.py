# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a restricted run may not do, how it is told so, and what it says about it at its end.

A restricted agent starts no program, uses no web, writes no git history and makes no picture. Its tools for that
(:data:`RIGHT_OF`) stay in the list the model reads, ``_execute_tool`` refuses every call of one, and the run
remembers what was refused (``_denied_unconfirmed`` with the reason :data:`NO_RIGHT`), so that it does not count as
finished when its task needed it. ``disabled_tools`` alone decides what runs.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from ..schedule_rights import starts

NO_RIGHT = "no-right"
# The right each of these tools needs.
RIGHT_OF: dict[str, str] = {
    "run_shell": "programs", "run_tests": "programs", "web_search": "web", "fetch_url": "web",
    "git_commit": "git", "git_push": "git", "generate_image": "pictures"}
# What a run without a right may not do, and what did not happen when a call needed it.
_MAY_NOT = {"programs": "run programs", "web": "use the web", "git": "commit or push", "pictures": "make pictures"}
_NOTHING = {"web": "nothing was read from the web", "git": "nothing was committed or pushed",
            "pictures": "no picture was made"}
_SHOWN_COMMAND = 60
# What git_status, git_diff and git_log tell too, or read_file does, and commands whose answer no file tool gives.
_GIT_LOOK = re.compile(r"git (?:status|diff|log --oneline|show [^\s:]+:\S+)(?: [^;&|<>`$\n]*)?")
# A look at what find or another look found: the part that hands it to a program that only reads.
_LOOKS_ON = re.compile(r" -exec (?:grep|cat|head|tail|wc) (?:(?! -exec )[^;&|<>`$\n])*?(?:\\;|';'|\+)(?=\s|$)"
                       r"|(?<!\s)\s*\|\s*xargs (?:-(?:0|r|n ?\d+) )*(?:grep|cat|head|tail|wc)(?: [^;&|<>`$\n]*)?$")
_ELSEWHERE = re.compile(r"[\s\"'=](?:/|~|\\(?!;)|[A-Za-z]:|\.\.)")
_NO_FILE_TOOL = re.compile(r"(?:^|[;&|(]\s*)(?:git|which|where|du|stat|file)\b")


def _only_looks(call, cwd: Path) -> bool:
    """Whether *call* is a run_shell command that only reads files of the project, as the file tools do."""
    command = call.args.get("command") if isinstance(call.args, dict) else None
    if call.name != "run_shell" or not isinstance(command, str):
        return False
    from ..shell_guard import is_read_only
    from ..tools.shell import executed_forms
    command = _LOOKS_ON.sub(lambda part: part[0] if _ELSEWHERE.search(part[0]) else "", command.strip())
    if _NO_FILE_TOOL.search(command):
        return bool(_GIT_LOOK.fullmatch(command))
    return all(is_read_only(form, cwd) for form in executed_forms(command))


def _only_tidies(call, cwd: Path, created: list) -> bool:
    """Whether *call* is a run_shell command that only deletes files the run *created* or that are not there."""
    command = call.args.get("command") if isinstance(call.args, dict) else None
    if call.name != "run_shell" or not isinstance(command, str) or re.search(r"[;&|<>`$*?~{}\n]", command):
        return False
    try:
        name, *words = shlex.split(command.replace("\\", "/"))
        files = [word for word in words if not word.startswith("-")]
        return name in ("rm", "del", "erase", "unlink", "Remove-Item") and bool(files) and all(
            Path(file).as_posix() in created or not (cwd / file).exists() for file in files)
    except (ValueError, OSError):
        return False


def _command(key: str) -> str:
    """The command in the arguments *key* of a call (``_call_key``) on one line, cut to a readable length."""
    try:
        args = json.loads(key)
    except (ValueError, RecursionError):
        return ""
    command = " ".join(str(args.get("command") or "").split()) if isinstance(args, dict) else ""
    return command if len(command) <= _SHOWN_COMMAND else command[:_SHOWN_COMMAND - 3].rstrip() + "..."


def _names(all_of: list[str], at_most: int = 3) -> str:
    shown = all_of[:at_most] + ([f"{len(all_of) - at_most} more"] if len(all_of) > at_most else [])
    return ", ".join(shown[:-1]) + (" and " if len(shown) > 1 else "") + shown[-1]


class _RightsMixin:
    """What the Agent may not do. *run_name* is what the run calls itself, *hide_refused* True keeps the tools it
    may not use out of the list the model reads."""

    if TYPE_CHECKING:
        cwd: Path
        restricted: bool
        _denied_unconfirmed: list
        _session_tests: Any

        @property
        def plan_mode(self) -> bool: ...

        @property
        def disabled_tools(self) -> frozenset: ...

        @property
        def run_nothing(self) -> bool: ...

        def _created_files(self) -> list[str]: ...

    run_name: str = "this session"
    hide_refused: bool = False
    _nothing_to_learn: bool = False       # a task of the session ordered a program and "run nothing" was on

    @property
    def refused_tools(self) -> frozenset:
        """The tools the model sees although every call of one is refused."""
        if not getattr(self, "restricted", False) or self.hide_refused:
            return frozenset()
        return frozenset(RIGHT_OF) & self.disabled_tools

    @property
    def hidden_tools(self) -> frozenset:
        """The tools the model neither sees nor is heard calling: the disabled ones without
        :attr:`refused_tools`."""
        return self.disabled_tools - self.refused_tools

    def rights_text(self) -> Optional[str]:
        """What the opening text says about :attr:`refused_tools`, "" when none is shown, None for a run that is
        not restricted."""
        if not self.restricted:
            return None
        rights = list(dict.fromkeys(_MAY_NOT[RIGHT_OF[name]] for name in RIGHT_OF if name in self.refused_tools))
        if not rights:
            return ""
        return (f" {self.run_name.capitalize()} may not {', '.join(rights[:-1])}{' or ' if rights[1:] else ''}{rights[-1]}: "
                "a call of such a tool is refused, and the answer says so. When the task needs one, call it once all the "
                "same, and never write down what it would have given.")

    def no_right(self, call) -> tuple[str, bool]:
        """What the model reads about the refused *call*, and whether the run did not do something for want of
        that right. ``("", False)`` when the call is no matter of a right."""
        right = RIGHT_OF.get(call.name)
        if not self.restricted or right is None:
            return "", False
        may_not = f"{call.name} was not run: {self.run_name} may not {_MAY_NOT[right]}"
        if _only_looks(call, self.cwd):
            return f"{may_not}. Look at files with read_file, list_dir, grep and search_files, and at git with git_status, git_diff and git_log.", False
        if _only_tidies(call, self.cwd, self._created_files()):
            return f"{may_not}. If a file of yours should go, name it in your answer.", False
        return (f"{may_not}, in no other way either. Do not call it again. Do not write down what it would have given, and "
                "change no file to make up for it. Do the rest of the task, and say in your answer what was not run and "
                "what is missing because of it."), not (self.hide_refused or self.plan_mode)

    def make_nothing_up(self) -> str:
        """What follows a reminder that the change asked for is not made, in a run that may not do everything: the
        way out for a change that needs what the run may not do. "" for any other run."""
        if self.run_nothing:
            return (' If it needs a command or a test to run first, write nothing: "run nothing" is on. Say in your answer '
                    "what should be run.")
        return (" If it needs something this run may not do, make nothing up: call the tool for that once, and say in your "
                "answer what is missing.") if self.refused_tools else ""

    def _refused_rights(self) -> list[tuple[str, str]]:
        return [(name, key) for name, key, reason in self._denied_unconfirmed
                if reason == NO_RIGHT and name in RIGHT_OF]

    def _orders_what_it_may_not(self, request: str) -> bool:
        """Whether *request* orders to start a program and this run may start none, for want of the right or with
        "run nothing" on."""
        may_not = self.run_nothing or self.restricted is True and "run_shell" in self.disabled_tools
        return bool(may_not) and not self.plan_mode and starts(request)

    def barred(self, request: str, changed: list, written: list, denied: bool = False) -> tuple[str, ...]:
        """What kept this run from doing what *request* needed, for its end. *changed* are the files that changed,
        *written* those the run wrote, which are named also when another call was *denied*. A test run refused after code changed counts only when *request* orders a program.
        With "run nothing" on a run that changed code says so in its line about the tests (``Facts.not_tested``)."""
        from .execution import denied_test
        ordered, commands, said = self._orders_what_it_may_not(request), [], []
        for name, key in self._refused_rights():
            right = RIGHT_OF[name]
            if right != "programs":
                said.append(f"{_NOTHING[right]}, because {self.run_name} may not {_MAY_NOT[right]}")
            elif not denied_test(name, key, self.cwd):
                commands.append(f"`{_command(key) or name}`")
            elif ordered or not any(map(self._session_tests.is_code, changed)):
                commands.append("the tests")
        commands = list(dict.fromkeys(commands))
        if commands:
            were = "were" if len(commands) > 1 or commands == ["the tests"] else "was"
            said.insert(0, f"{_names(commands)} {were} not run, because {self.run_name} may not run programs")
        elif ordered and self.restricted is True:
            said.insert(0, f"the task starts a program, but {self.run_name} may not run programs")
        elif ordered and not any(map(self._session_tests.is_code, changed)):
            said.insert(0, 'the task starts a program, but "run nothing" is on')
            self._nothing_to_learn = True
        said = list(dict.fromkeys(said))
        if (said or denied) and written:
            said.append(f"{_names(written)} {'was' if len(written) == 1 else 'were'} written without it")
        return tuple(said)
