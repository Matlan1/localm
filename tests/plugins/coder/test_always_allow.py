# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every question of the coder says why it is asked and offers "always": a yes covers the one
call, "always" what the line beside it says, for the rest of the session."""

from __future__ import annotations

import dataclasses
import json
import re
import threading
from pathlib import Path

import pytest

from localm.plugins.coder import asks, display
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.asks import ALSO, BOXES, REASONS, current_question
from localm.plugins.coder.jobs_run import KillTarget
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.sessions import CoderSession
from localm.plugins.coder.tools import ToolResult
from localm.plugins.coder.tools.registry import TOOL_REGISTRY
from tests.plugins.coder.test_project_demands import _Backend

STATIC = Path(__file__).resolve().parents[3] / "localm" / "plugins" / "gui" / "static"
WRITE, OTHER = ("write_file", {"path": "a.txt", "content": "1"}), ("write_file", {"path": "b.txt", "content": "2"})
SHELL, SHELL2 = ("run_shell", {"command": "make a"}), ("run_shell", {"command": "make b"})
COMMIT = ("git_commit", {"message": "m"})


class _Person:
    """Answers each question and notes what it says: the codes of its reasons and its box."""

    def __init__(self, always=False, yes=True):
        self.always, self.yes, self.seen, self.exact = always, yes, [], []

    def __call__(self, call, agent=None):
        question = current_question()
        box = question.box
        self.seen.append(([r.code for r in question.reasons], box and box.code, box and list(box.also)))
        self.exact.append(display.exact_approval_required())
        question.always = self.always
        return self.yes


@pytest.fixture(autouse=True)
def _tools_that_do_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "data"))
    for name in ("write_file", "run_shell", "git_commit", "git_push", "run_tests", "kill_shell_job"):
        monkeypatch.setitem(TOOL_REGISTRY, name, dataclasses.replace(
            TOOL_REGISTRY[name], fn=lambda *a, **k: ToolResult.success("ran")))


def _made(tmp_path, person, auto=True, **kw):
    folder = tmp_path / "project"
    folder.mkdir(exist_ok=True)
    return Agent(_Backend(), cwd=folder, auto_approve=auto, self_verify=False, confirm_handler=person, **kw)


def _does(agent, name, args, lenient="", interactive=False):
    call = ToolCall(name=name, args=dict(args), raw="", start=0, end=0, lenient=bool(lenient))
    if lenient:
        agent._loose_unasked[id(call)] = "" if lenient == "format" else lenient
    return agent._execute_tool(call, interactive)


def _registers(monkeypatch, agent, name, like, **fields):
    """Let *agent* have the tool *name* of a server or plugin, made after *like*."""
    monkeypatch.setitem(TOOL_REGISTRY, name, dataclasses.replace(TOOL_REGISTRY[like], name=name, **fields))
    agent._mcp_tool_names = frozenset({name})


def _set(monkeypatch, name, value):
    monkeypatch.setattr(Agent, name, lambda self, call: value)


def _outside(monkeypatch, agent):
    agent._untrusted_in_context = True


def _data(monkeypatch, agent):
    _set(monkeypatch, "_data_guard_verdict", "localm's settings")


def _data_unknown(monkeypatch, agent):
    from localm.plugins.coder import data_guard

    def fails(*a, **k):
        raise OSError("no")
    monkeypatch.setattr(data_guard, "check", fails)


def _unchecked(monkeypatch, agent):
    from localm.plugins.coder import shell_guard

    def fails(*a, **k):
        raise ValueError("no")
    monkeypatch.setattr(shell_guard, "classify", fails)


def _programs(*names):
    def setup(monkeypatch, agent):
        from localm.plugins.coder.tools import git
        monkeypatch.setattr(git, "git_programs", lambda cwd, push_to=None: names)
        agent._always.add(("tool", "write_file"))
        agent.auto_approve = False
    return setup


def _writes_unasked(monkeypatch, agent):
    agent._always.add(("tool", "write_file"))
    agent.auto_approve = False


def _job(code):
    def setup(monkeypatch, agent):
        monkeypatch.setattr(Agent, "_kept_job_verdict", lambda self, call: KillTarget(
            "job", code, "npm start" if call.args["job_id"] == "c" else "npm run dev"))
    return setup


def _nothing(monkeypatch, agent):
    pass


from localm.plugins.coder.agent.execution import _IN_REASONING, _QUOTED, _UNREAD  # noqa: E402

CASES = {
    "outside": (_outside, WRITE, OTHER, "", (["outside"], "tool", ["outside"]), False),
    "outside, a command": (_outside, SHELL, SHELL2, "", (["outside"], "tool", ["outside"]), False),
    "format": (_nothing, WRITE, OTHER, "format", (["format"], "tool", ["format"]), False),
    "quoted": (_nothing, WRITE, OTHER, _QUOTED, (["quoted"], "call", []), True),
    "too many to read": (_nothing, WRITE, OTHER, _UNREAD, (["quoted"], "call", []), True),
    "reasoning": (_nothing, SHELL, SHELL2, _IN_REASONING, (["reasoning"], "call", []), True),
    "data, a command": (_data, SHELL, SHELL2, "", (["data"], "command", []), True),
    "data, a file": (_data, WRITE, OTHER, "", (["data"], "call", []), True),
    "data not checked": (_data_unknown, SHELL, SHELL2, "", (["data_unchecked"], "command", []), True),
    "not checked": (_unchecked, SHELL, SHELL2, "", (["unchecked"], "command", []), True),
    "git": (_programs("cat"), COMMIT, ("git_commit", {"message": "n"}), "", (["git_programs"], "tool", ["git_programs"]), False),
    "git cannot be read": (_programs("git settings that could not be read (OSError)"), COMMIT, ("git_commit", {"message": "n"}), "",
                           (["git_unread"], "tool", ["git_unread"]), False),
    "tests": (_writes_unasked, ("run_tests", {}), ("run_tests", {"path": "x"}), "", (["code"], "tool", []), False),
    "kept job": (_job("job_kept"), ("kill_shell_job", {"job_id": "a"}), ("kill_shell_job", {"job_id": "c"}), "",
                 (["job_kept"], "job", []), True),
    "job of another": (_job("job_other"), ("kill_shell_job", {"job_id": "a"}), ("kill_shell_job", {"job_id": "c"}), "",
                       (["job_other"], "job", []), True),
    "job of nobody": (_job("job_unknown"), ("kill_shell_job", {"job_id": "a"}), ("kill_shell_job", {"job_id": "c"}), "",
                      (["job_unknown"], "job", []), True),
}
each_case = pytest.mark.parametrize("case", CASES)


@each_case
def test_a_yes_covers_one_call(tmp_path, monkeypatch, case):
    setup, (name, args), _, lenient, says, _ = CASES[case]
    person = _Person()
    agent = _made(tmp_path, person)
    setup(monkeypatch, agent)
    for _ in range(2):
        assert _does(agent, name, args, lenient).ok
    assert person.seen == [says, says] and person.exact == [True, True]


@each_case
def test_always_covers_what_the_line_says(tmp_path, monkeypatch, case):
    setup, (name, args), (name2, args2), lenient, says, narrow = CASES[case]
    person = _Person(always=True)
    agent = _made(tmp_path, person)
    setup(monkeypatch, agent)
    assert _does(agent, name, args, lenient).ok and _does(agent, name, args, lenient).ok
    assert person.seen == [says]
    assert _does(agent, name2, args2, lenient).ok
    assert len(person.seen) == (2 if narrow else 1)
    child = Agent(_Backend(), cwd=agent.cwd, auto_approve=agent.auto_approve, self_verify=False, parent=agent,
                  name="kid", confirm_handler=person)
    child._untrusted_in_context = agent._untrusted_in_context
    assert _does(child, name, args, lenient).ok and len(person.seen) == (2 if narrow else 1)
    kept = set(agent._always)
    agent.reset()
    assert kept and agent._always == set()


@each_case
def test_the_persons_own_list_asks_each_time_and_offers_no_box(tmp_path, monkeypatch, case):
    setup, (name, args), _, lenient, says, _ = CASES[case]
    person = _Person(always=True)
    agent = _made(tmp_path, person, always_confirm={name})
    setup(monkeypatch, agent)
    for _ in range(2):
        assert _does(agent, name, args, lenient).ok
    assert person.seen == [(says[0], None, None)] * 2


@each_case
def test_a_no_does_not_run_it_and_keeps_nothing(tmp_path, monkeypatch, case):
    setup, (name, args), _, lenient, _, _ = CASES[case]
    person = _Person(always=True, yes=False)
    agent = _made(tmp_path, person)
    setup(monkeypatch, agent)
    before = set(agent._always)
    assert not _does(agent, name, args, lenient).ok and agent._always == before


def test_ordinary_questions_say_nothing_more_and_keep_their_own_box(tmp_path):
    person = _Person()
    agent = _made(tmp_path, person, auto=False)
    for name, args in (WRITE, SHELL, COMMIT, ("git_push", {})):
        assert _does(agent, name, args).ok
    assert person.seen == [([], None, None)] * 4 and person.exact == [False] * 4
    assert agent._always == set()


def test_several_reasons_stand_in_one_question_and_the_narrowest_wins(tmp_path, monkeypatch):
    person = _Person(always=True)
    agent = _made(tmp_path, person)
    _programs("cat")(monkeypatch, agent)
    _outside(monkeypatch, agent)
    assert _does(agent, *COMMIT).ok and _does(agent, *COMMIT).ok
    assert person.seen == [(["git_programs", "outside"], "tool", ["git_programs", "outside"])]
    _data(monkeypatch, agent)
    assert _does(agent, *SHELL).ok
    assert person.seen[1:] == [(["data", "outside"], "command", [])]
    monkeypatch.setattr(Agent, "_data_guard_verdict", lambda self, call: None)
    assert _does(agent, *SHELL2).ok, "a box for one command let another run"
    assert person.seen[2:] == [(["outside"], "tool", ["outside"])]


def test_another_program_asks_again(tmp_path, monkeypatch):
    person = _Person(always=True)
    agent = _made(tmp_path, person)
    _programs("cat")(monkeypatch, agent)
    assert _does(agent, *COMMIT).ok
    _programs("cat", "sh x")(monkeypatch, agent)
    assert _does(agent, *COMMIT).ok and _does(agent, *COMMIT).ok
    assert len(person.seen) == 2


def test_always_for_writes_makes_the_projects_code_ask(tmp_path, monkeypatch):
    person = _Person(always=True)
    agent = _made(tmp_path, person, auto=False)
    agent._untrusted_in_context = True
    assert agent._hook_run_gate() is None
    assert _does(agent, *WRITE).ok
    assert "write_file" in agent._session_allowed_tools() and agent._hook_run_gate() == "confirm"


@pytest.mark.parametrize("tool", ["git_push", "git_commit"])
def test_always_for_git_alone_changes_no_code_and_asks_nothing_more(tmp_path, tool):
    person = _Person()
    agent = _made(tmp_path, person, auto=False)
    agent._session_allowed.add(tool)
    assert agent._hook_run_gate() is None
    assert _does(agent, "run_tests", {}).ok and person.seen == [([], None, None)]
    agent.disabled_tools = frozenset({"run_shell"})
    assert agent._hook_run_gate() is None


@pytest.mark.parametrize("tool", ["git_commit", "git_push", "dispatch_parallel", "spawn_agent_background"])
@pytest.mark.parametrize("others", ["listed", "disabled"])
def test_git_starts_no_program_unasked_when_only_its_tool_runs_unasked(tmp_path, monkeypatch, tool, others):
    from localm.plugins.coder.tools import git
    monkeypatch.setitem(TOOL_REGISTRY, tool, dataclasses.replace(
        TOOL_REGISTRY[tool], fn=lambda *a, **k: ToolResult.success("ran")))
    monkeypatch.setattr(git, "git_programs", lambda cwd, push_to=None: ("cat",))
    from localm.plugins.coder.agent.constants import _AGENT_EXEC_TOOLS
    own = _AGENT_EXEC_TOOLS if tool in _AGENT_EXEC_TOOLS and others == "disabled" else {tool}
    rest = {name for name, td in TOOL_REGISTRY.items() if td.destructive and name not in own and not name.startswith("git_")}
    person = _Person()
    agent = _made(tmp_path, person, **({"always_confirm": rest} if others == "listed" else {"disabled_tools": frozenset(rest)}))
    monkeypatch.setattr("localm.netpolicy.network_mode", lambda *a, **k: "allow")
    args = {"git_commit": {"message": "m"}, "git_push": {}, "dispatch_parallel": {"tasks": ["x"]}}.get(tool, {"task": "x"})
    done = _does(agent, tool, args)
    if others == "listed":
        assert done.ok and person.seen == [(["git_programs"], "tool", ["git_programs"])]
    else:
        assert not done.ok and person.seen == [] and "run_shell is disabled" in done.output


@pytest.mark.parametrize("name", ["mcp_far_send", "plugin_x_do"])
@pytest.mark.parametrize("outside", [False, True])
def test_a_tool_of_a_server_or_plugin_is_no_project_code_and_its_box_holds(tmp_path, monkeypatch, name, outside):
    person = _Person(always=True)
    agent = _made(tmp_path, person, auto=False)
    _registers(monkeypatch, agent, name, "run_tests", destructive=True, confirm_always=True, params={})
    if outside:
        agent._untrusted_in_context = True
        assert _does(agent, name, {}).ok and _does(agent, name, {}).ok
        agent._untrusted_in_context = False
    else:
        agent._session_allowed.add(name)
    agent._always.add(("tool", "write_file"))
    assert _does(agent, name, {}).ok
    assert person.seen == ([(["outside"], "tool", ["outside"])] if outside else [])


@pytest.mark.parametrize("name", ["mcp_far_send", "plugin_x_do"])
def test_the_box_of_a_servers_tool_holds_with_commands_switched_off(tmp_path, monkeypatch, name):
    person = _Person()
    agent = _made(tmp_path, person, auto=False)
    _registers(monkeypatch, agent, name, "run_tests", destructive=True, confirm_always=True, params={})
    agent.disabled_tools = frozenset({"run_shell"})
    agent._session_allowed.add(name)
    done = _does(agent, name, {})
    assert done.ok, done.output
    assert person.seen == []


def test_the_person_is_told_which_job_and_why_also_on_their_own_list(tmp_path, monkeypatch, capsys):
    typed = []
    monkeypatch.setattr(display.console, "input", lambda prompt="": typed.append(str(prompt)) or "y")
    agent = _made(tmp_path, None, always_confirm={"kill_shell_job"})
    _job("job_kept")(monkeypatch, agent)
    agent._always.add(("job", "npm run dev"))
    assert _does(agent, "kill_shell_job", {"job_id": "a"}, interactive=True).ok
    assert 'Stop "npm run dev"?' in typed[0] and "a=allow" not in typed[0]
    assert "You keep this job running." in capsys.readouterr().out


def test_the_question_about_search_services_says_the_reason_too(tmp_path, monkeypatch):
    from localm.plugins.coder.agent import execution
    monkeypatch.setitem(TOOL_REGISTRY, "web_search", dataclasses.replace(
        TOOL_REGISTRY["web_search"], fn=lambda *a, **k: ToolResult.success("found")))
    monkeypatch.setattr(execution, "choice_needed", lambda: True)
    monkeypatch.setattr("localm.netpolicy.network_mode", lambda *a, **k: "allow")
    person = _Person()
    agent = _made(tmp_path, person)
    agent.may_choose_search = agent._untrusted_in_context = True
    assert _does(agent, "web_search", {"query": "x"}).ok
    assert person.seen == [(["outside"], None, None)]


def test_exactly_this_call_of_another_tool_counts_its_timeout(tmp_path, monkeypatch):
    person = _Person(always=True)
    agent = _made(tmp_path, person)
    _registers(monkeypatch, agent, "mcp_far_wait", "run_shell", params={"timeout": {"type": "number"}})
    _data(monkeypatch, agent)
    for name, args, asked in (("run_shell", {"command": "x"}, 1), ("mcp_far_wait", {}, 3)):
        for timeout in (1, 2):
            assert _does(agent, name, {**args, "timeout": timeout}).ok
        assert len(person.seen) == asked


@pytest.mark.parametrize("setup", [_data, _outside])
def test_another_folder_asks_again(tmp_path, monkeypatch, setup):
    person = _Person(always=True)
    agent = _made(tmp_path, person)
    setup(monkeypatch, agent)
    assert _does(agent, *SHELL).ok and _does(agent, *SHELL).ok and len(person.seen) == 1
    (tmp_path / "other").mkdir()
    agent.set_cwd(tmp_path / "other")
    assert _does(agent, *SHELL).ok and len(person.seen) == 2


def test_the_terminal_says_the_reason_and_what_a_covers(tmp_path, monkeypatch, capsys):
    typed = []
    monkeypatch.setattr(display.console, "input", lambda prompt="": typed.append(str(prompt)) or "a")
    agent = _made(tmp_path, None)
    _data(monkeypatch, agent)
    for _ in range(2):
        assert _does(agent, *SHELL, interactive=True).ok
    said = " ".join(capsys.readouterr().out.split())
    assert len(typed) == 1 and "a=allow this session" in typed[0]
    assert said.count("This call reaches LocaLM's own data: config.json.") == 1
    assert said.count("a = always allow exactly this command in this session") == 1


def test_the_page_gets_reasons_and_box_and_its_answer_counts(tmp_path, monkeypatch):
    folder = tmp_path / "project"
    folder.mkdir()
    session = CoderSession(folder, _Backend(), auto_approve=True, mode="log")
    try:
        _outside(monkeypatch, session.agent)
        done = []
        run = threading.Thread(target=lambda: done.append(_does(session.agent, *WRITE)), daemon=True)
        run.start()
        card = None
        for _ in range(500):
            card = next((e for e in session.history if e["type"] == "confirm_request"), None)
            if card and session.answer_confirm(card["confirm_id"], True, always_allow=True):
                break
            run.join(0.02)
        run.join(20)
        assert card is not None and done[0].ok
        assert card["reasons"] == [{"code": "outside", "args": {}}] and card["exact"] is True
        assert card["box"] == {"code": "tool", "args": {"tool": "write_file"}, "also": ["outside"]}
        later = threading.Thread(target=lambda: done.append(_does(session.agent, *OTHER)), daemon=True)
        later.start()
        later.join(20)
        assert len([e for e in session.history if e["type"] == "confirm_request"]) == 1
        assert session.allowed_tools == set() and done[1].ok
        from localm.plugins.coder import kept_page
        [asked] = [e for e in kept_page.kept(list(session.history)) if e["type"] == "asked"]
        assert asked["reasons"] == card["reasons"]
    finally:
        session.close()


def _catalog(lang):
    if lang != "en":
        return json.loads((STATIC / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
    text = (STATIC / "app" / "i18n-en.js").read_text(encoding="utf-8")
    return {k: json.loads(v) for k, v in re.findall(r'^  "(coder\.ask[^"]*)": ("(?:[^"\\]|\\.)*"),$', text, re.M)}


@pytest.mark.parametrize("lang", ["en", "de", "es", "fr"])
def test_the_page_has_words_for_every_reason_and_box(lang):
    words = _catalog(lang)
    for group, codes in (("askWhy", REASONS), ("askBox", set(BOXES) - {"tool"}), ("askAlso", ALSO)):
        assert {k.rpartition(".")[2] for k in words if k.startswith(f"coder.{group}.")} == set(codes)
    if lang == "en":
        assert {code: words[f"coder.askWhy.{code}"] for code in REASONS} == REASONS
        assert {code: words[f"coder.askAlso.{code}"] for code in ALSO} == {c: f", {t}" for c, t in ALSO.items()}
        for code in set(BOXES) - {"tool"}:
            box = asks.Box(code, {"job": "{job}"}, (), frozenset())
            assert words[f"coder.askBox.{code}"].lower() == asks.Question((), box).box_line()


def _steps(agent):
    """What the page is told of each step from now on: why it ran without a question, if it did."""
    events = []
    agent.on_event = events.append
    return lambda: [e.get("unasked") for e in events if e["type"] == "tool_result"]


def test_a_step_says_that_the_tool_was_allowed_for_the_session(tmp_path):
    session = CoderSession(tmp_path, _Backend(), auto_approve=False)
    try:
        told = _steps(session.agent)
        session.allowed_tools.add("run_shell")
        assert _does(session.agent, *SHELL).ok
        assert told() == ["session"]
    finally:
        session.close()


def test_a_step_says_it_too_when_a_question_with_a_reason_was_answered_always(tmp_path, monkeypatch):
    agent = _made(tmp_path, _Person(always=True))
    told = _steps(agent)
    _outside(monkeypatch, agent)
    assert _does(agent, *SHELL).ok and _does(agent, *SHELL).ok
    assert told() == [None, "session"], "the first was asked about, the second was not"


def test_a_step_says_it_too_after_always_in_the_terminal(tmp_path, monkeypatch):
    agent = _made(tmp_path, None, auto=False)
    told = _steps(agent)
    monkeypatch.setattr(display.console, "input", lambda *a, **k: "a")
    assert _does(agent, *SHELL, interactive=True).ok and _does(agent, *SHELL, interactive=True).ok
    assert told() == [None, "session"]


def test_a_step_that_did_not_run_says_nothing_of_a_question(tmp_path, monkeypatch):
    session = CoderSession(tmp_path, _Backend(), auto_approve=False)
    try:
        session.allowed_tools.add("run_shell")
        told = _steps(session.agent)
        monkeypatch.setattr(Agent, "_stopped_by_switch", lambda self, call, tool_def, interactive: (
            self._step_ended(call, "not_run", "not run") or ToolResult.error("off")))
        assert not _does(session.agent, *SHELL).ok
        assert told() == [None]
    finally:
        session.close()


def test_a_step_that_never_asks_says_nothing_of_a_question(tmp_path):
    agent = _made(tmp_path, _Person(), auto=False)
    told = _steps(agent)
    assert _does(agent, "list_dir", {"path": "."}).ok
    assert told() == [None]


def test_a_saved_conversation_keeps_why_a_step_ran_without_a_question():
    from localm.plugins.coder import kept_page
    step = {"type": "tool_result", "tool": "run_shell", "call_id": "c1", "ok": True, "unasked": "session"}
    call = {"type": "tool_call", "tool": "run_shell", "args": {"command": "make a"}, "call_id": "c1"}
    shown = kept_page.played(json.loads(json.dumps(kept_page.kept([call, step]))))
    assert [e.get("unasked") for e in shown if e["type"] == "tool_result"] == ["session"]


def test_a_step_says_that_questions_are_switched_off(tmp_path):
    agent = _made(tmp_path, _Person())
    told = _steps(agent)
    assert _does(agent, *SHELL).ok and _does(agent, "list_dir", {"path": "."}).ok
    assert told() == ["auto_approve", None], "a tool that never asks says nothing"


@pytest.mark.parametrize("trusted,says", [(True, "trusted"), (False, None)])
def test_a_step_says_that_the_project_trusts_the_mcp_server(tmp_path, monkeypatch, trusted, says):
    from localm.plugins.coder import mcp
    server = type("Server", (), {"trusted": trusted, "warnings": [], "name": "s",
                                 "tools": [{"name": "look", "description": "", "inputSchema": {}}]})()
    monkeypatch.setattr(mcp, "pooled_server", lambda *a, **k: server)
    monkeypatch.setattr(mcp, "_make_tool_fn", lambda *a: lambda cwd, **k: ToolResult.success("ran"))
    monkeypatch.delitem(TOOL_REGISTRY, "mcp_s_look", raising=False)
    names, _ = mcp.register_mcp_tools(tmp_path, servers={"s": {"command": "x"}})
    try:
        person = _Person()
        agent = _made(tmp_path, person, auto=False)
        agent._mcp_tool_names = frozenset(names)
        told = _steps(agent)
        assert _does(agent, "mcp_s_look", {}).ok
        assert told() == [says] and len(person.seen) == (0 if trusted else 1)
    finally:
        TOOL_REGISTRY.pop("mcp_s_look", None)
