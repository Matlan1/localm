# SPDX-License-Identifier: AGPL-3.0-or-later
"""The one question per folder before the project's own checks run: who is
asked, when, what the answer covers and where it does not count.

Real Agent and CoderSession instances over real check runs; only the model's
replies and the person's answers are scripted."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.plugins.coder import display, hook_trust, predone_checks, project_checks
from localm.plugins.coder.agent.constants import EXECUTES_PROJECT_CODE
from localm.plugins.coder.cli import hooks_cli, repl
from localm.plugins.coder.hook_trust import checks_answer, remember_checks
from localm.plugins.coder.project_checks import (
    AGAIN, DECLINED, MODEL_NOTE, NOBODY, NOT_ASKED)
from localm.plugins.coder.session_tests import SessionRun
from localm.plugins.coder.sessions import CoderSession, SessionUnavailable
from tests.plugins.coder.test_session_test_gate import _call, _make_agent, _run

ALWAYS, SESSION, NEVER, NOT_NOW = (True, True), (True, False), (False, True), (False, False)


def _write(value: int, path: str = "mod.py") -> str:
    return _call("write_file", path=path, content=f"x = {value}\n")


_WRITE = _write(1)


@pytest.fixture(autouse=True)
def _no_bytecode(monkeypatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "proj"
    folder.mkdir()
    return folder


def _counting(folder: Path, name: str = "ran.txt") -> list[str]:
    """A check command that adds a line to *name* in the folder it runs in."""
    return [sys.executable, "-c", f"open({name!r}, 'a').write('x\\n')"]


def _runs(folder: Path, name: str = "ran.txt") -> int:
    log = folder / name
    return len(log.read_text().splitlines()) if log.exists() else 0


class _Person:
    """Answers the question with *answers* in order; None ends it unanswered."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, names):
        self.asked.append(names)
        return self.answers.pop(0)


def _agent(folder: Path, person=None, **kwargs):
    kwargs.setdefault("auto_approve", False)
    kwargs.setdefault("verify_cmd", _counting(folder))
    kwargs.setdefault("confirm_handler", lambda call, agent=None: True)
    agent = _make_agent(folder, **kwargs)
    agent.checks_asker = person
    return agent


def _linter(folder: Path, monkeypatch):
    """A flake8 the project configures, which counts its runs in lint.txt."""
    (folder / ".flake8").write_text("[flake8]\n", encoding="utf-8")
    monkeypatch.setattr(predone_checks, "_tool_command",
                        lambda cwd, name, files, download=None: _counting(folder, "lint.txt"))


# --- the kept answer ------------------------------------------------------- #

def test_a_kept_answer_lives_beside_the_trust_records(tmp_path):
    a, b, config = tmp_path / "a", tmp_path / "b", tmp_path / "a" / ".localcoder" / "config.toml"
    remember_checks(a, False)
    remember_checks(b, True)
    hook_trust.remember_trust(config, "digest")
    assert (checks_answer(a), checks_answer(b), checks_answer(tmp_path)) == (False, True, None)
    assert hook_trust.is_trusted(config, "digest") and not hook_trust.is_trusted(a, "digest")
    hook_trust.forget_checks(a)
    assert (checks_answer(a), checks_answer(b)) == (None, True)
    assert hook_trust.is_trusted(config, "digest")


# --- asking ---------------------------------------------------------------- #

def test_an_approved_write_asks_once_and_a_kept_yes_is_not_asked_again(project):
    person = _Person(ALWAYS)
    _run(_agent(project, person), "add x", [_WRITE])
    assert person.asked == [["the project's test command"]] and _runs(project) == 1
    _run(_agent(project, _Person()), "add y", [_write(2, "other.py")])
    assert _runs(project) == 2


def test_the_question_comes_before_the_models_answer(project):
    order = []

    def person(names):
        order.append("asked")
        return SESSION

    agent, replies = _agent(project, person), [_WRITE, "Done.", "Done."]
    with patch.object(agent, "_call_llm",
                      side_effect=lambda *a, **k: order.append("model") or replies.pop(0)):
        agent.run_task("add x")
    assert order[:3] == ["model", "asked", "model"]


@pytest.mark.parametrize("said, runs, asked_again", [
    (SESSION, 1, True), (NOT_NOW, 0, True), (NEVER, 0, False)])
def test_what_each_answer_does_now_and_in_the_next_session(project, said, runs, asked_again):
    first, second = _Person(said), _Person(NOT_NOW)
    agent = _agent(project, first)
    _run(agent, "add x", [_WRITE])
    _run(agent, "change x", [_write(2)])
    assert len(first.asked) == 1 and _runs(project) == runs * 2
    _run(_agent(project, second), "add y", [_write(3, "other.py")])
    assert bool(second.asked) is asked_again and _runs(project) == runs * 2


def test_a_question_without_an_answer_keeps_nothing_and_comes_back_next_task(project):
    person = _Person(None, SESSION)
    agent = _agent(project, person)
    _run(agent, "add x", [_WRITE, _write(2)])
    assert len(person.asked) == 1 and _runs(project) == 0
    assert checks_answer(project) is None and not agent.checks_session
    _run(agent, "change x", [_write(3)])
    assert len(person.asked) == 2 and _runs(project) == 1


def test_no_question_in_a_folder_without_checks_until_one_appears(project):
    person = _Person(NOT_NOW)
    agent = _agent(project, person, verify_cmd=None)
    _run(agent, "add x", [_WRITE])
    assert not person.asked
    _run(agent, "add a test", [_call(
        "write_file", path="test_mod.py", content="def test_a():\n    assert True\n")])
    assert person.asked == [["pytest"]]


def test_a_sub_agent_is_sent_off_only_after_the_question(project):
    order = []
    agent = _agent(project, lambda names: order.append("asked") or SESSION)
    with patch.object(agent, "_execute_tools",
                      side_effect=lambda calls, interactive: order.append("sent") or []):
        agent._run_calls([SimpleNamespace(name="spawn_agent_background")], False)
    assert order == ["asked", "sent"]


# --- what an answer covers -------------------------------------------------- #

@pytest.mark.parametrize("said, runs", [(True, 1), (False, 0)])
def test_the_answer_covers_a_check_added_later(project, monkeypatch, said, runs):
    remember_checks(project, said)
    _linter(project, monkeypatch)
    _run(_agent(project, _Person()), "add x", [_WRITE])
    assert _runs(project, "lint.txt") == runs


@pytest.mark.parametrize("kwargs", [
    {"auto_approve": True}, {"auto_approve": True, "confirm_handler": None}])
def test_a_no_holds_where_everything_is_approved(project, monkeypatch, kwargs):
    remember_checks(project, False)
    _linter(project, monkeypatch)
    answer, _ = _run(_agent(project, **kwargs), "add x", [_WRITE])
    assert _runs(project) == 0 and _runs(project, "lint.txt") == 0
    assert answer.count(DECLINED) == 1


def test_a_no_stops_the_sessions_own_tests_too(project):
    remember_checks(project, False)
    agent = _agent(project, _Person(), verify_cmd=None)
    with patch("localm.plugins.coder.session_tests.run_session_tests",
               return_value=SessionRun("passed", ["test_mod.py"])) as ran:
        _run(agent, "add a test", [_call(
            "write_file", path="test_mod.py", content="def test_a():\n    assert True\n")])
    ran.assert_not_called()


def test_an_unwatched_session_does_not_blame_the_typed_command(project, monkeypatch):
    _linter(project, monkeypatch)
    agent = _agent(project)
    agent.typed_verify = agent.verify_cmd
    answer, _ = _run(agent, "add x", [_WRITE])
    assert _runs(project) == 1 and NOBODY in answer and "Check found" not in answer


def test_a_providers_model_is_told_the_no_and_starts_again_after_it_is_taken_back(project):
    agent = _agent(project, _Person(NEVER))
    record = agent.__dict__["_provider_rec"] = SimpleNamespace(
        told=[], instruct=lambda text: record.told.append(text),
        invalidate=lambda: record.told.append("again"))
    agent._verify_refusal("check", False)
    project_checks.ask_again(agent)
    assert record.told == [MODEL_NOTE, "again"]


def test_the_linter_line_names_only_what_starts(project, monkeypatch, capsys):
    (project / "util.py").write_text("x = 1\n", encoding="utf-8")
    _linter(project, monkeypatch)
    (project / "eslint.config.js").write_text("", encoding="utf-8")
    started = []
    predone_checks.run_lint(project, ["util.py", "README.md"],
                            started=lambda *what: started.append(what))
    assert started == [("flake8", ["util.py"])]


def test_a_typed_command_runs_and_the_linter_still_meets_the_no(project, monkeypatch):
    remember_checks(project, False)
    _linter(project, monkeypatch)
    agent = _agent(project, _Person())
    agent.typed_verify = agent.verify_cmd
    _run(agent, "add x", [_WRITE])
    assert _runs(project) == 1 and _runs(project, "lint.txt") == 0


def _config(folder: Path, monkeypatch) -> str:
    monkeypatch.setattr("localm.plugins.coder.hook_trust.project_trusted", lambda cwd: True)
    (folder / ".localcoder").mkdir()
    (folder / ".localcoder" / "config.toml").write_text('verify = "exit 0"\n', encoding="utf-8")
    return "exit 0"


@pytest.mark.parametrize("own, questions", [(True, 0), (False, 1)])
def test_only_the_folders_own_trusted_command_needs_no_question(
        project, monkeypatch, own, questions):
    command = _config(project, monkeypatch)
    folder = project if own else project / "sub"
    folder.mkdir(exist_ok=True)
    person = _Person(NOT_NOW)
    agent = _agent(folder, person, verify_cmd=command)
    assert (agent._verify_refusal(command, False) is None) is own
    assert len(person.asked) == questions
    remember_checks(folder, False)
    assert agent._verify_refusal(command, False) == DECLINED


# --- where nobody is asked --------------------------------------------------- #

def test_approving_everything_needs_no_question(project):
    person = _Person()
    _run(_agent(project, person, auto_approve=True), "add x", [_WRITE])
    assert _runs(project) == 1 and not person.asked


def test_a_session_that_confirms_every_run_keeps_its_question_per_run(project):
    calls = []
    agent = _agent(project, _Person(), auto_approve=True,
                   always_confirm={EXECUTES_PROJECT_CODE},
                   confirm_handler=lambda call, agent=None: calls.append(call.name) or True)
    _run(agent, "add x", [_WRITE])
    _run(agent, "change x", [_write(2)])
    assert calls == ["run_hook", "run_hook"] and _runs(project) == 2


def test_nobody_to_ask_runs_nothing_and_says_how_to(project):
    answer, _ = _run(_agent(project), "add x", [_WRITE])
    assert _runs(project) == 0
    assert "Use --verify" in answer and "--yes" in answer


def test_a_kept_yes_does_not_stand_in_where_nobody_is_there(project):
    remember_checks(project, True)
    _run(_agent(project), "add x", [_WRITE])
    assert _runs(project) == 0


def test_an_answer_that_cannot_be_read_runs_nothing(project):
    store = hook_trust._store()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("{broken", encoding="utf-8")
    person = _Person()
    answer = _agent(project, person)._verify_refusal("check", False)
    assert "could not be read" in answer and str(store) in answer and not person.asked


def test_an_answer_that_cannot_be_kept_holds_for_the_session(project):
    agent = _agent(project, _Person(ALWAYS))
    with patch.object(project_checks, "remember_checks", side_effect=OSError("full")), \
         patch("localm.plugins.coder.agent.print_warning") as said:
        assert agent._verify_refusal("check", False) is None
    assert "this session only" in said.call_args_list[0].args[0]
    assert agent._verify_refusal("check", False) is None and checks_answer(project) is None


# --- after a no ------------------------------------------------------------- #

@pytest.mark.parametrize("command", ["kept", None])
def test_after_a_no_the_model_is_not_asked_to_run_tests(project, command):
    remember_checks(project, False)
    agent = _agent(project, _Person(), self_verify=True,
                   **({} if command else {"verify_cmd": None}))
    _run(agent, "add x", [_WRITE])
    sent = " ".join(str(m["content"]) for m in agent._messages if m["role"] == "user")
    assert "[self-verification]" in sent and "re-read the changed files" in sent
    assert "run_tests" not in sent and "Verification `" not in agent._working_state_block()


def test_the_prompt_says_the_no_until_it_is_taken_back(project):
    agent = _agent(project, _Person(NEVER))
    assert MODEL_NOTE not in agent._system_prompt
    assert agent._verify_refusal("check", False) == DECLINED
    assert MODEL_NOTE in agent._system_prompt
    project_checks.ask_again(agent)
    assert MODEL_NOTE not in agent._system_prompt and checks_answer(project) is None


# --- sub-agents, /cd, plan auto-run ------------------------------------------ #

def test_a_sub_agent_uses_the_answer_of_the_folder_it_was_started_in(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    remember_checks(other, True)
    root = _agent(project, _Person())
    child = _agent(project, parent=root)
    root.set_cwd(other)
    assert child._verify_refusal("check", False) == NOT_ASKED
    remember_checks(project, True)
    assert child._verify_refusal("check", False) is None


def test_a_sub_agent_never_asks_and_its_result_says_what_is_missing(project):
    person = _Person()
    answer, _ = _run(_agent(project, parent=_agent(project, person)), "add x", [_WRITE])
    assert NOT_ASKED in answer and not person.asked and _runs(project) == 0


def test_verification_off_holds_for_sub_agents(project):
    from localm.plugins.coder.tools.agents import _isolated_verify_cmd
    root = _agent(project)
    root.verify_off = True
    assert _isolated_verify_cmd(root, project) is None
    assert _agent(project, parent=root).verify_off is True


def test_moving_drops_a_typed_command_and_goal_mode_and_detects_again(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    remember_checks(other, True)
    agent = _agent(project, _Person())
    agent.verify_cmd = agent.typed_verify = agent.goal_cmd = "typed for the first folder"
    with patch("localm.plugins.coder.verify.detect_verify_command", return_value=["npm", "test"]):
        agent.set_cwd(other)
        assert (agent.verify_cmd, agent.typed_verify, agent.goal_cmd) == (["npm", "test"], None, None)
        agent.verify_off, agent.verify_cmd = True, None
        agent.set_cwd(project)
    assert agent.verify_cmd is None and agent.checks_folder == project


def test_the_same_folder_again_drops_nothing(project):
    agent = _agent(project, _Person())
    agent.typed_verify = agent.goal_cmd = "typed"
    agent.set_cwd(project / ".")
    assert (agent.typed_verify, agent.goal_cmd) == ("typed", "typed")


def test_moving_survives_a_folder_whose_check_cannot_be_detected(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    agent = _agent(project, _Person())
    with patch("localm.plugins.coder.verify.detect_verify_command", side_effect=AttributeError("x")):
        agent.set_cwd(other)
    assert agent.verify_cmd is None and agent.checks_folder == other


def test_moving_takes_the_verify_key_just_trusted_and_asks_once(project, tmp_path):
    other = tmp_path / "other"
    (other / ".localcoder").mkdir(parents=True)
    (other / ".localcoder" / "config.toml").write_text('verify = "exit 0"\n', encoding="utf-8")
    (other / ".flake8").write_text("", encoding="utf-8")
    agent = _agent(project, _Person())
    with patch.object(hooks_cli.console, "input", return_value="a") as asked:
        repl._handle_command(f"/cd {other.as_posix()}", agent)
    assert agent.verify_cmd == "exit 0" and asked.call_count == 1
    assert checks_answer(other) is True


def test_an_approved_plan_that_runs_by_itself_still_asks(project):
    person = _Person(NOT_NOW)
    agent = _agent(project, person)
    agent._begin_plan_autorun()
    assert agent._verify_refusal("check", False) == DECLINED and len(person.asked) == 1


# --- names ------------------------------------------------------------------- #

def test_the_list_names_checks_and_starts_nothing(project, monkeypatch):
    (project / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    for config in (".flake8", "ruff.toml", "eslint.config.js"):
        (project / config).write_text("", encoding="utf-8")
    monkeypatch.setattr("localm.plugins.coder.tools.diagnostics.find_ruff",
                        lambda: str(project.parent / "elsewhere" / "ruff"))
    with patch("subprocess.Popen", side_effect=AssertionError("started a program")):
        assert project_checks.folder_checks(project, ["C:/n/npm.CMD", "test"]) == ["npm test", "flake8"]
    (project / "node_modules" / ".bin").mkdir(parents=True)
    (project / "node_modules" / ".bin" / "eslint").write_text("", encoding="utf-8")
    monkeypatch.setattr("localm.plugins.coder.tools.diagnostics.find_ruff",
                        lambda: str(project / ".venv" / "ruff"))
    assert predone_checks.project_linters(project) == ["ruff", "flake8", "eslint"]


@pytest.mark.parametrize("command, name", [
    (["py", "-m", "pytest", "-q"], "pytest"), (["/x/cargo", "test"], "cargo test"),
    (["./gradlew", "test"], "gradle test"), (["ctest"], "ctest"),
    (["/x/tool"], "the project's test command"), ("make check", "make check")])
def test_check_names(command, name):
    assert project_checks.check_name(command) == name


def test_a_linter_from_the_pc_runs_unasked_but_not_after_a_no(project, monkeypatch):
    (project / "ruff.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr("localm.plugins.coder.tools.diagnostics.find_ruff",
                        lambda: str(project.parent / "elsewhere" / "ruff"))
    person = _Person()
    agent = _agent(project, person, verify_cmd=None)
    assert agent._verify_refusal("lint", False, "lint") is None and not person.asked
    remember_checks(project, False)
    assert agent._verify_refusal("lint", False, "lint") == DECLINED


# --- the terminal -------------------------------------------------------------- #

@pytest.mark.parametrize("typed, said", [
    (["a"], ALWAYS), (["Y"], SESSION), (["n"], NEVER), ([""], NOT_NOW),
    (["what?", "/verify", "yes"], SESSION), (["no"], NEVER), (["always"], ALWAYS), (["/exit"], None), ([EOFError], None),
    ([KeyboardInterrupt], None)])
def test_the_terminal_question(typed, said):
    with patch.object(display.console, "input", side_effect=typed), \
         patch.object(display.console, "print") as shown:
        assert display.ask_project_checks(["npm test", "eslint"]) == said
    assert "npm test, eslint" in str(shown.call_args_list[0].args[0])
    assert bool(display.consume_prompt_ended()) is (said is None)


@pytest.mark.parametrize("setup, words", [
    (dict(person=True), "asks before it runs it here for the first time"),
    (dict(person=True, kept=True), "must exit 0"),
    (dict(person=True, kept=False), "you declined this project's checks"),
    (dict(auto_approve=True), "must exit 0"),
    (dict(auto_approve=True, disabled_tools=frozenset({"run_shell"})), "run_shell is disabled"),
    (dict(), "Use --verify"),
])
def test_the_start_line_says_what_will_happen(project, setup, words):
    kept = setup.pop("kept", None)
    if kept is not None:
        remember_checks(project, kept)
    person = _Person() if setup.pop("person", False) else None
    assert words in project_checks.status_line(_agent(project, person, **setup))


def test_verify_ask_forgets_and_says_when_it_could_not(project, capsys):
    remember_checks(project, False)
    agent = _agent(project, _Person())
    repl._handle_command("/verify", agent)
    assert "not run: you said no" in capsys.readouterr().out
    with patch.object(project_checks, "forget_checks", side_effect=OSError("locked")):
        repl._handle_command("/verify ask", agent)
    assert "it still applies" in capsys.readouterr().out.replace("\n", " ")
    assert checks_answer(project) is False
    repl._handle_command("/verify ask", agent)
    assert AGAIN in capsys.readouterr().out.replace("\n", " ") and checks_answer(project) is None


def test_verify_ask_never_turns_a_no_into_an_unasked_run(project):
    remember_checks(project, False)
    agent = _agent(project, _Person(), auto_approve=True)
    assert "Your answer stays" in project_checks.ask_again(agent)
    assert checks_answer(project) is False


_NPM = patch("localm.plugins.coder.verify.detect_verify_command", return_value=["npm", "test"])


@pytest.mark.parametrize("kwargs", [
    {}, {"auto_approve": True, "always_confirm": {EXECUTES_PROJECT_CODE}}])
@pytest.mark.parametrize("said, on", [(SESSION, True), (NEVER, False), (None, False)])
def test_goal_auto_asks_and_a_no_keeps_goal_mode_off(project, said, on, kwargs):
    person = _Person(said)
    agent = _agent(project, person, **kwargs)
    with _NPM:
        repl._handle_command("/goal auto", agent)
    assert (agent.goal_cmd is not None) is on and person.asked == [["npm test"]]


@pytest.mark.parametrize("kwargs, words", [
    ({"auto_approve": True, "disabled_tools": frozenset({"run_shell"})}, "run_shell is disabled"),
    ({}, NOBODY)])
def test_goal_auto_says_why_it_stays_off(project, kwargs, words):
    assert words in project_checks.goal_refusal(_agent(project, **kwargs), ["npm", "test"])


def test_goal_auto_names_its_command_and_asks_again_after_an_ended_prompt(project):
    (project / ".flake8").write_text("", encoding="utf-8")
    asked = []

    def person(names):
        asked.append(names)
        display._prompt_ended.set(display.PROMPT_NO_ANSWER)

    agent = _agent(project, person)
    agent.verify_cmd = agent.typed_verify = "typed"
    with _NPM:
        repl._handle_command("/goal auto", agent)
        repl._handle_command("/goal auto", agent)
    assert asked == [["npm test", "flake8"]] * 2 and not agent.stop_pending


@pytest.mark.parametrize("typed, sent", [("y", 1), (KeyboardInterrupt, 0), ("/exit", 0)])
def test_a_goal_question_ended_before_a_task_starts_no_task(project, monkeypatch, typed, sent):
    agent = _agent(project, display.ask_project_checks)
    agent.goal_cmd, agent.goal_detected = ["npm", "test"], True
    lines = iter([("do it", []), ("exit", [])])
    monkeypatch.setattr(repl, "_read_input", lambda *a, **k: next(lines))
    monkeypatch.setattr(repl, "_setup_readline", lambda agent: None)
    with patch.object(display.console, "input", side_effect=[typed]), \
         patch.object(repl, "_run_goal_loop", return_value=(True, "")) as goal, \
         patch.object(agent, "chat") as chat:
        repl._repl(agent)
    assert goal.call_count == sent and not chat.called


def test_a_typed_goal_is_not_asked_about(project):
    agent = _agent(project, _Person())
    remember_checks(project, False)
    repl._handle_command("/goal npm test", agent)
    assert agent.goal_cmd == "npm test" and agent.goal_detected is False


@pytest.mark.parametrize("typed, said", [("a", ALWAYS), ("y", SESSION), ("", NOT_NOW)])
def test_the_localcoder_question_covers_the_checks(project, capsys, typed, said):
    (project / ".localcoder").mkdir()
    (project / ".localcoder" / "system.md").write_text("Be brief.\n", encoding="utf-8")
    (project / ".flake8").write_text("", encoding="utf-8")
    with patch.object(hooks_cli.console, "input", return_value=typed):
        assert hooks_cli.settle_project_trust(
            project, trust_flag=False, can_prompt=True, list_checks=True) == said
    assert "own checks, run after tasks that change files: flake8" in capsys.readouterr().out


def test_the_localcoder_question_leaves_a_kept_no_alone(project, capsys):
    (project / ".localcoder").mkdir()
    (project / ".localcoder" / "system.md").write_text("Be brief.\n", encoding="utf-8")
    (project / ".flake8").write_text("", encoding="utf-8")
    remember_checks(project, False)
    with patch.object(hooks_cli.console, "input", return_value="a"):
        assert hooks_cli.settle_project_trust(
            project, trust_flag=False, can_prompt=True, list_checks=True) is None
    assert "own checks" not in capsys.readouterr().out and checks_answer(project) is False


# --- the web session ------------------------------------------------------------ #

class _Stub:
    model_id = "stub-model"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def set_tools(self, defs):
        pass


def _ask(session, answer) -> tuple:
    """Put the question in *session*, call ``answer(session, confirm id)`` once
    it is open and return what the question gave and its events."""
    got = []
    thread = threading.Thread(target=lambda: got.append(session._ask_project_checks(["npm test"])))
    thread.start()
    deadline = time.monotonic() + 30
    while not session._pending and time.monotonic() < deadline:
        time.sleep(0.01)
    answer(session, next(iter(session._pending)))
    thread.join(30)
    return got[0], [e for e in session.history if e["type"].startswith("confirm_")]


@pytest.mark.parametrize("approved, remember, principal, said", [
    (True, True, None, ALWAYS), (False, True, None, NEVER), (True, False, None, SESSION),
    (True, True, "someone", SESSION)])
def test_a_card_answer(project, approved, remember, principal, said):
    session = CoderSession(project, _Stub(), auto_verify=False)
    session.principal = principal
    got, (request, resolved) = _ask(session, lambda s, i: s.answer_confirm(
        i, approved, always_allow=True, remember=remember))
    assert got == said and not session.allowed_tools
    assert request["args"] == {"checks": ["npm test"], "can_remember": principal is None}
    assert resolved["approved"] is approved and resolved["timed_out"] is False


def test_a_card_open_at_a_stop_is_no_answer(project):
    session = CoderSession(project, _Stub(), auto_verify=False)
    got, (_, resolved) = _ask(session, lambda s, i: s.stop())
    assert got is None and resolved["timed_out"] is True and checks_answer(project) is None


def test_setting_the_shown_command_again_does_not_make_it_typed(project):
    session = CoderSession(project, _Stub(), auto_verify=False)
    session.verify_cmd = session.agent.verify_cmd = ["npm", "test"]
    session.set_verify("npm test")
    assert session.agent.verify_cmd == ["npm", "test"] and session.agent.typed_verify is None
    remember_checks(project, False)
    assert session.info()["verify_declined"] is True
    session.set_verify("npm run other")
    assert session.agent.typed_verify == "npm run other"
    assert session.info()["verify_declined"] is False and session.info()["checks_declined"] is True


def test_a_web_session_follows_the_folder_and_reports_the_no(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    remember_checks(other, False)
    session = CoderSession(project, _Stub())
    assert session.info()["checks_declined"] is False
    with patch("localm.plugins.coder.verify.detect_verify_command", return_value=["npm", "test"]):
        session.set_cwd(other)
    info = session.info()
    assert (info["verify"], info["checks_declined"], info["checks_ask_again"]) == ("npm test", True, True)
    session.ask_checks_again()
    assert session.info()["checks_declined"] is False and checks_answer(other) is None


def test_only_the_owners_session_can_be_asked_again(project):
    remember_checks(project, False)
    session = CoderSession(project, _Stub(), auto_verify=False)
    session.principal = "someone"
    assert session.info()["checks_ask_again"] is False
    with pytest.raises(SessionUnavailable):
        session.ask_checks_again()
    assert checks_answer(project) is False
