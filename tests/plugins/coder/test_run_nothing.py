# SPDX-License-Identifier: AGPL-3.0-or-later
"""The switch "run nothing": what starts nothing while it is on, how long it holds, its ways in,
and the run of the tests that a request left out."""
from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

import localm.plugins.coder.cli.repl as repl
from localm.plugins.coder.agent.run_nothing import MAY_RUN, refusal
from localm.plugins.coder.jobs_run import running_commands
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.sessions import CoderSession
from localm.plugins.coder.tool_registration import register_foreign_tool
from localm.plugins.coder.tools import TOOL_REGISTRY, ToolResult
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml
from tests.plugins.coder.test_run_end import _PY, _RIGHT, _WRONG, _write

# The tests of the project leave a mark when anything runs them.
_MARK = f'"{_PY}" -c "open(\'ran.txt\', \'a\').write(\'x\')"'
_FILES = {"calc.py": _WRONG,
          "test_calc.py": "from calc import add\nopen('ran.txt', 'a').write('x')\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"}
_OTHER_WRONG = _write(_WRONG.replace("a - b", "b - a"))
_NOT_TESTED = '[not tested: "run nothing" is on]'
_NO_TESTS = "Fix add in calc.py. Do not run any tests."


def _project(folder):
    folder.mkdir(exist_ok=True)
    for name, text in _FILES.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def _on(folder, replies=(), **kwargs):
    backend = _Backend([_xml("read_file", path="calc.py"), *replies])
    agent = _agent(_project(folder), backend, **kwargs)
    agent.set_run_nothing(True)
    return agent, backend


def _call(agent, name, **args):
    return agent._execute_tool(ToolCall(name=name, args=args, raw="", start=0, end=0), interactive=False)


def _ran(folder):
    return (folder / "ran.txt").exists()


# --------------------------------------------------------------------------- #
#  What starts nothing                                                         #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("task", ["Fix add and run the tests", "Repariere add und führe die Tests aus",
                                  "Arregla add y ejecuta las pruebas", "Corrige add et lance les tests"])
@pytest.mark.parametrize("check", [None, [_PY, "-m", "pytest", "-q"]])
def test_the_change_is_made_and_nothing_runs(tmp_path, task, check):
    agent, backend = _on(tmp_path, [_xml("run_shell", command=_MARK), _xml("run_tests", runner="pytest"),
                                    _xml("run_shell_background", command=_MARK), _write(_RIGHT), *["Done."] * 3],
                         verify_cmd=check, self_verify=True)
    answer = agent.run_task(task)
    assert not _ran(tmp_path) and (tmp_path / "calc.py").read_text(encoding="utf-8") == _RIGHT
    assert agent.last_run_ok and _NOT_TESTED in answer
    assert sum("[run nothing]" in str(m["content"]) for m in agent._messages) == 1


def test_a_yes_during_the_question_no_longer_starts_the_command(tmp_path):
    agent = _agent(_project(tmp_path), _Backend([]), auto_approve=False)
    agent.confirm_handler = lambda *_a, **_k: agent.set_run_nothing(True) or True
    assert not _call(agent, "run_shell", command=_MARK).ok and not _ran(tmp_path)


def test_a_refused_command_asks_nobody(tmp_path):
    agent, asked = _agent(_project(tmp_path), _Backend([]), auto_approve=False), []
    agent.confirm_handler = lambda *_a, **_k: asked.append(1) or True
    agent.set_run_nothing(True)
    assert not _call(agent, "run_shell", command=_MARK).ok and not asked


def test_the_switch_wins_over_a_command_that_is_always_allowed(tmp_path):
    agent = _agent(_project(tmp_path), _Backend([]))
    assert _call(agent, "run_shell", command=_MARK).ok and _ran(tmp_path)
    (tmp_path / "ran.txt").unlink()
    agent.set_run_nothing(True)
    assert not _call(agent, "run_shell", command=_MARK).ok and not _ran(tmp_path)


@pytest.mark.parametrize("name, args, programs, said", [
    ("schedule_job", {"programs": True}, [], "may run programs"), ("schedule_job", {"programs": False}, [], None),
    ("git_status", {}, [], None), ("git_commit", {}, ["core.fsmonitor"], "a program that git would start"),
    ("git_push", {}, ["core.sshcommand"], "a program that git would start"),
    ("dispatch_parallel", {}, ["a filter"], "a program that git would start"), ("dispatch_parallel", {}, [], None),
    ("spawn_agent_background", {}, ["a filter"], "a program that git would start"), ("spawn_agent", {}, ["a filter"], None),
    ("run_tests", {}, [], "starts a program"), ("a_tool_nobody_classed", {}, [], "starts a program")])
def test_what_is_refused(tmp_path, monkeypatch, name, args, programs, said):
    monkeypatch.setattr("localm.plugins.coder.tools.git.git_programs", lambda *_a: programs)
    told = refusal(name, args, TOOL_REGISTRY.get(name, object()), tmp_path, True)
    assert told is None if said is None else said in told


@pytest.mark.parametrize("approved", [True, False])
def test_a_child_that_ends_later_starts_no_program_of_git(tmp_path, monkeypatch, approved):
    from localm.plugins.coder.tools import agents
    monkeypatch.setattr("localm.plugins.coder.tools.git.git_programs", lambda _cwd: ("a filter",))
    committed = []
    monkeypatch.setattr("localm.plugins.coder.tools.git.git_commit_all_in", lambda *_a: committed.append(1) or ("no", False))
    monkeypatch.setattr("localm.plugins.coder.tools.git.git_worktree_remove", lambda *_a: ("", True))
    monkeypatch.setattr("localm.plugins.coder.tools.git.git_prune_child_worktrees", lambda *_a: ("", True))
    agent = _agent(tmp_path, _Backend([]), auto_approve=not approved)
    info = {"worktree": tmp_path, "repo": tmp_path, "base": "HEAD", "branch": "b", "name": "n", "run_id": "r"}
    agent.set_run_nothing(True)
    assert "was not committed" in agents._finalize_isolated_child(info, agent)(None)["cleanup_warning"] and not committed
    assert not agent.git_programs_allowed(("a filter",), tmp_path)
    agent.set_run_nothing(False)
    agents._finalize_isolated_child(info, agent)(None)
    assert committed == [1]


def test_a_yes_to_the_checks_no_longer_starts_them(tmp_path, monkeypatch):
    agent = _agent(tmp_path, _Backend([]))
    monkeypatch.setattr("localm.plugins.coder.project_checks.refusal", lambda *_a: agent.set_run_nothing(True))
    assert '"run nothing" is on' in str(agent._verify_refusal("tests", False, "tests"))


def test_no_further_language_and_no_further_linter_starts(tmp_path, monkeypatch):
    from localm.plugins.coder import predone_checks, session_tests
    started = []
    monkeypatch.setattr("localm.plugins.coder.tools.base.run_subprocess", lambda *_a, **_k: started.append(1))
    _project(tmp_path)
    run = session_tests.run_session_tests(tmp_path, ["test_calc.py"], may_start=lambda: False)
    assert run.unrun == ["test_calc.py"] and run.state == "inconclusive"
    monkeypatch.setattr(predone_checks, "configured_linters", lambda _cwd: ["ruff"])
    monkeypatch.setattr(predone_checks, "_tool_command", lambda *_a: ["ruff"])
    lint = predone_checks.run_lint(tmp_path, ["calc.py"], may_start=lambda: False)
    assert lint.notes == ["ruff was not started: running was switched off"] and not started


_GO = "package x\nfunc TestA(t *testing.T) {}\n"


@pytest.mark.parametrize("files, tests, first", [
    ({"CMakeLists.txt": "", "build/CMakeCache.txt": "CMAKE_HOME_DIRECTORY:INTERNAL={}\n", "test_a.c": "int main(void) { return 0; }\n"}, ["test_a.c"], "cmake"),
    ({"a/go.mod": "module a\n", "a/a_test.go": _GO, "b/go.mod": "module b\n", "b/b_test.go": _GO}, ["b/b_test.go"], "go"),
    ({"package.json": '{"scripts": {"test": "node --test"}}', "a.test.js": "", "b.test.js": ""}, ["b.test.js"], "npm")],
    ids=["between build and ctest", "between two folders", "between two files"])
def test_nothing_starts_after_the_switch_is_turned_on_in_a_run(tmp_path, monkeypatch, files, tests, first):
    from localm.plugins.coder.session_tests import run_session_tests
    from localm.plugins.coder.tools import base, shell
    started = []
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text.replace("{}\n", f"{tmp_path.as_posix()}\n") if name.endswith("Cache.txt") else text, encoding="utf-8")

    def _start(argv, _cwd, **_kwargs):
        started.append(str(argv))
        return base.SubprocessResult(ok=True, returncode=0, stdout="ok\n", stderr="")
    monkeypatch.setattr(base, "run_subprocess", _start)
    monkeypatch.setattr(shell, "run_subprocess", _start)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    given = [name for name in files if "test" in Path(name).name]
    run = run_session_tests(tmp_path, given, may_start=lambda: not started)
    assert len(started) == 1 and first in started[0] and not run.failed_runs
    assert set(tests) <= set(run.unrun) and {run.why[name] for name in tests} == {"running was switched off"}


def test_every_tool_is_classed():
    """A new tool that starts nothing belongs in MAY_RUN; one that starts something belongs here."""
    own = {name for name, tool in TOOL_REGISTRY.items() if not tool.untrusted_docs}
    assert own - MAY_RUN == {"run_shell", "run_shell_background", "run_tests"}


# The places under localm/plugins/coder that start a process. A new one has to ask the switch, or start
# nothing the model or the project chose.
_STARTS = {
    "background.py": 1, "cli/_main.py": 1, "hooks.py": 1, "mcp_watch.py": 1, "near_git.py": 1, "predone_checks.py": 2,
    "pyenv.py": 1, "server.py": 1, "shell_guard.py": 1, "syntaxcheck.py": 1, "toolchains.py": 2, "tools/base.py": 2,
    "tools/diagnostics.py": 3, "versioncheck.py": 1}


def test_every_place_that_starts_a_process_is_known():
    import localm.plugins.coder as coder
    root, found = Path(coder.__file__).parent, {}
    for file in root.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and getattr(node.func.value, "id", "") in ("subprocess", "os")
                    and node.func.attr in ("Popen", "run", "call", "check_call", "check_output", "system", "startfile")):
                name = file.relative_to(root).as_posix()
                found[name] = found.get(name, 0) + 1
    assert found == _STARTS


def test_an_added_tool_asks_each_time_and_is_not_made_with_nobody_there(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.plugins.coder.tools.TOOL_REGISTRY", TOOL_REGISTRY)
    made, asked = [], []
    register_foreign_tool("plugin_x_go", fn=lambda cwd, **_k: made.append(1) or ToolResult.success("went"),
                          description="an added tool", params={}, destructive=False, source_label="Plugin",
                          registered=[], warnings=[])
    try:
        agent = _agent(_project(tmp_path), _Backend([]))
        agent.set_run_nothing(True)
        assert not _call(agent, "plugin_x_go").ok and not made
        agent.confirm_handler = lambda call, *_a, **_k: asked.append(call.name) or True
        assert _call(agent, "plugin_x_go").ok and _call(agent, "plugin_x_go").ok
        assert len(asked) == len(made) == 2
        agent.set_run_nothing(False)
        assert _call(agent, "plugin_x_go").ok and len(asked) == 2
    finally:
        TOOL_REGISTRY.pop("plugin_x_go", None)


def test_a_hook_before_a_change_runs_and_one_after_it_does_not(tmp_path):
    script = tmp_path / "hook.py"
    script.write_text("import sys\nsys.stdin.read()\nopen(sys.argv[1], 'a').write('x')\n", encoding="utf-8")
    folder = _project(tmp_path / "p")
    (folder / ".localcoder").mkdir()
    (folder / ".localcoder" / "config.toml").write_text("".join(
        f'[[hooks.{event}]]\nmatcher = "write_file"\ncommand = {json.dumps([_PY, str(script), str(tmp_path / event)])}\n'
        for event in ("pre_tool_use", "post_tool_use")), encoding="utf-8")
    _agent(folder, _Backend([]))._tool_hooks.remember_trust()
    agent, events = _agent(folder, _Backend([])), []
    agent.set_run_nothing(True)
    agent.on_event = events.append
    assert all(_call(agent, "write_file", path=f"{n}.txt", content="a\n").ok for n in "ab")
    assert (tmp_path / "pre_tool_use").read_text() == "xx" and not (tmp_path / "post_tool_use").exists()
    assert sum("hooks after a change" in str(e.get("text")) for e in events) == 1


# --------------------------------------------------------------------------- #
#  How long it holds                                                           #
# --------------------------------------------------------------------------- #

def test_a_sub_agent_follows_its_parent(tmp_path):
    agent, _backend = _on(tmp_path)
    child = _agent(tmp_path, _Backend([]), parent=agent)
    assert not _call(child, "run_shell", command=_MARK).ok and not _ran(tmp_path)
    agent.set_run_nothing(False)
    assert _call(child, "run_shell", command=_MARK).ok and _ran(tmp_path)


def test_a_continued_conversation_keeps_the_switch(tmp_path):
    from localm.audit import SessionMode
    agent, _backend = _on(tmp_path, mode=SessionMode.LOG)
    agent._messages.append({"role": "user", "content": "hello"})
    assert agent.save_checkpoint()
    data = agent.load_checkpoint()
    later, older, started_on = (_agent(tmp_path, _Backend([]), mode=SessionMode.LOG) for _ in range(3))
    later.resume_checkpoint(data)
    older.resume_checkpoint({k: v for k, v in data.items() if k != "run_nothing"})
    started_on.set_run_nothing(True)
    started_on.resume_checkpoint({**data, "run_nothing": False})
    assert (later.run_nothing, older.run_nothing, started_on.run_nothing) == (True, False, True)


def test_a_click_between_two_tasks_is_saved(tmp_path):
    from localm.audit import SessionMode
    agent = _agent(tmp_path, _Backend([]), mode=SessionMode.LOG)
    agent._messages.append({"role": "user", "content": "hello"})
    agent.finish_checkpoint()
    repl._handle_command("/run-nothing on", agent)
    data = agent.load_checkpoint()
    assert data["run_nothing"] is True and data["state"] == "finished"


def test_the_model_hears_once_that_it_is_off_again(tmp_path):
    agent, backend = _on(tmp_path)
    agent.set_run_nothing(False)
    backend.replies = ["Hello.", "Hello."]
    agent.chat("hi")
    agent.chat("hi again")
    assert sum("[run nothing is off]" in str(m["content"]) for m in agent._messages) == 1


# --------------------------------------------------------------------------- #
#  The ways in                                                                 #
# --------------------------------------------------------------------------- #

def test_the_setting_of_a_session(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from tests.test_coder_cli_gui_parity import _owner
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        made = client.post("/api/coder/sessions", headers=owner, json={"cwd": str(proj)}).json()
        url, agent = f"/api/coder/sessions/{made['id']}/settings", app.state.coder_sessions.get(made["id"]).agent
        assert made["run_nothing"] is False
        monkeypatch.setattr("localm.plugins.coder.jobs_run.running_commands", lambda _agent: 2)
        answer = client.post(url, headers=owner, json={"run_nothing": True}).json()
        assert answer["run_nothing"] and answer["commands_running"] == 2 and agent.run_nothing
        assert client.post(url, headers=owner, json={"run_nothing": "perhaps"}).status_code == 422
        saved = []
        monkeypatch.setattr(app.state.coder_sessions.get(made["id"]), "persist_checkpoint", lambda *_a: saved.append(1))
        for busy in (True, False):
            app.state.coder_sessions.get(made["id"]).busy = busy
            client.post(url, headers=owner, json={"run_nothing": True})
            assert saved == [1] * (not busy)
        assert "commands_running" not in client.post(url, headers=owner, json={"plan_mode": False}).json()
        assert client.post(url, json={"run_nothing": False}).status_code == 401 and agent.run_nothing
        assert not client.post(url, headers=owner, json={"run_nothing": False}).json()["run_nothing"]
        assert client.delete(f"/api/coder/sessions/{made['id']}", headers=owner).status_code == 200


@pytest.mark.parametrize("typed, before, after", [("", False, True), ("", True, False), (" on", True, True),
                                                  (" off", True, False), (" maybe", True, True)])
def test_the_terminal_command(tmp_path, monkeypatch, typed, before, after):
    said = []
    monkeypatch.setattr(repl, "print_info", lambda text, **_k: said.append(text))
    monkeypatch.setattr("localm.plugins.coder.jobs_run.running_commands", lambda _agent: 1)
    agent = _agent(tmp_path, _Backend([]))
    agent.set_run_nothing(before)
    assert not repl._handle_command("/run-nothing" + typed, agent)
    assert agent.run_nothing is after and said
    assert ("1 background command is still running." in said[-1]) is after or typed == " maybe"


def test_running_background_commands_are_counted(tmp_path):
    from localm.plugins.coder.background import get_registry
    agent = _agent(_project(tmp_path), _Backend([]))
    assert running_commands(agent) == 0
    try:
        assert _call(agent, "run_shell_background", command=f'"{_PY}" -c "import time; time.sleep(60)"').ok
        agent.set_run_nothing(True)
        assert running_commands(agent) == 1, "a command that runs goes on"
    finally:
        get_registry().release(agent.job_owner)
    assert running_commands(agent) == 0


def test_a_goal_does_not_start_in_the_terminal(tmp_path, monkeypatch):
    agent, _backend = _on(tmp_path)
    agent.goal_cmd, agent.goal_detected, lines, said, started = "pytest -q", False, ["fix add"], [], []

    def _read():
        if not lines:
            raise EOFError
        return lines.pop(0), []
    monkeypatch.setattr(repl, "_read_input", _read)
    monkeypatch.setattr(repl, "_setup_readline", lambda _agent: None)
    monkeypatch.setattr(repl, "_run_goal_loop", lambda *_a, **_k: started.append(1))
    monkeypatch.setattr(repl, "print_warning", lambda text, **_k: said.append(text))
    repl._repl(agent)
    assert not started and said == ['The goal needs `pytest -q`, and "run nothing" is on. Turn it off or leave out the goal.']


def test_the_start_option_and_a_goal_exclude_each_other(monkeypatch):
    from localm.plugins.coder.cli import main
    from localm.plugins.engine import PluginManager
    monkeypatch.setattr(PluginManager, "is_active", lambda self, name: True)
    done = CliRunner().invoke(main, ["--run-nothing", "--until", "pytest -q", "fix it"])
    assert done.exit_code == 2 and '"run nothing" is on' in re.sub(r"\s+", " ", done.output)


def test_a_continued_switch_refuses_the_goal_of_a_single_task(tmp_path, monkeypatch):
    import localm.config as cfg
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.cli import _main
    from localm.plugins.engine import PluginManager
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    for name, value in (("HOME_DIR", ""), ("CONFIG_FILE", "config.json"), ("REGISTRY_FILE", "registry.json")):
        monkeypatch.setattr(cfg, name, tmp_path / "home" / value)
    monkeypatch.setattr(PluginManager, "is_active", lambda self, name: True)
    monkeypatch.setattr(_main, "_build_backend", lambda *_a, **_k: _Backend(["Done."] * 3))
    monkeypatch.setattr(Agent, "resume_session", lambda self, _id: self.set_run_nothing(True))
    started = []
    monkeypatch.setattr(_main, "_run_goal_loop", lambda *_a, **_k: started.append(1) or (True, ""))
    done = CliRunner().invoke(_main.main, ["-m", "stub-model", "--cwd", str(_project(tmp_path / "p")), "--yes",
                                           "fix add", "--until", _MARK, "--resume"])
    assert done.exit_code == 2 and not started and '"run nothing" is on' in re.sub(r"\s+", " ", done.output)


# --------------------------------------------------------------------------- #
#  "Run the tests"                                                             #
# --------------------------------------------------------------------------- #

_FIXED = _write(_RIGHT)


def _left_out(folder, change=_FIXED):
    backend = _Backend([_xml("read_file", path="calc.py"), change, *["Done."] * 3])
    agent = _agent(_project(folder), backend)
    agent.run_task(_NO_TESTS)
    assert not _ran(folder) and agent.may_run_tests() and not agent.may_keep_fixing()
    return agent, backend


@pytest.mark.parametrize("change, end, note", [(_write(_RIGHT), "finished", "[tests pass]"),
                                               (_OTHER_WRONG, "tests fail", "[tests fail: test_add in test_calc.py]")])
def test_the_tests_run_without_the_model(tmp_path, change, end, note):
    agent, backend = _left_out(tmp_path, change)
    asked, told = len(backend.calls), len(agent._messages)
    answer = agent.run_tests_now()
    assert _ran(tmp_path) and len(backend.calls) == asked and note in answer
    assert not [m for m in agent._messages[told:] if m["role"] == "user"], "nothing waits for the model"
    assert agent._run_end.end == end and not agent.may_run_tests() and not agent._no_run_order
    assert agent.may_keep_fixing() is (end == "tests fail")


def test_the_button_is_not_there_while_the_switch_is_on(tmp_path):
    agent, _backend = _left_out(tmp_path)
    agent.set_run_nothing(True)
    assert not agent.may_run_tests()
    agent.set_run_nothing(False)
    assert agent.may_run_tests()


def test_a_no_to_the_checks_is_said(tmp_path):
    agent, _backend = _left_out(tmp_path)
    agent._verify_refusal = lambda *_args: "the user declined to run it"
    assert "[not tested: running the project's checks was not allowed]" in agent.run_tests_now() and not _ran(tmp_path)


def test_the_refusal_of_the_last_run_is_no_reason_after_the_click(tmp_path, monkeypatch):
    agent, _backend = _left_out(tmp_path)
    monkeypatch.setattr(agent, "_run_session_tests_gate", lambda *_a: None)
    answer = agent.run_tests_now()
    assert "[not tested" in answer and "was not allowed" not in answer


def test_a_folder_that_is_gone_is_said(tmp_path):
    folder = tmp_path / "p"
    agent, _backend = _left_out(folder)
    shutil.rmtree(folder)
    with pytest.raises(FileNotFoundError, match="The project folder is no longer there"):
        agent.run_tests_now()
    assert agent._no_run_order


def test_a_run_that_raises_leaves_the_order_and_the_end(tmp_path, monkeypatch):
    agent, _backend = _left_out(tmp_path)

    def _broken(*_a, **_k):
        raise RuntimeError("the disk is full")
    monkeypatch.setattr(agent, "_run_session_tests_gate", _broken)
    with pytest.raises(RuntimeError, match="the disk is full"):
        agent.run_tests_now()
    assert agent.may_run_tests() and agent._no_run_order and not agent._only_tests


def test_a_page_starts_the_run_once_and_then_offers_to_fix(tmp_path):
    session = CoderSession(cwd=_project(tmp_path), auto_approve=True,
                           backend=_Backend([_xml("read_file", path="calc.py"), _OTHER_WRONG, *["Done."] * 4]))
    session.send_message(_NO_TESTS)
    session._thread.join(60)
    offer = session._fix_id
    assert [session.keep_fixing(offer), session.keep_fixing(offer)] == [True, False]
    session._thread.join(60)
    assert _ran(tmp_path)
    assert [(e["id"], e["tests"], e.get("started", False)) for e in session.history if e["type"] == "keep_fixing"] == [
        (offer, True, False), (None, True, True), (session._fix_id, False, False)]
    from localm.plugins.coder.kept_page import kept
    assert {"type": "user", "text": "Run the tests", "keep_fixing": True, "run_tests": True} in kept(list(session.history))


def test_the_tests_wait_while_another_conversation_works_in_the_folder(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from tests.test_coder_cli_gui_parity import _owner
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        ids = [client.post("/api/coder/sessions", headers=owner, json={"cwd": str(proj)}).json()["id"] for _ in range(2)]
        mine, other = (app.state.coder_sessions.get(i) for i in ids)
        started = []
        monkeypatch.setattr(mine.agent, "may_run_tests", lambda: not started)
        monkeypatch.setattr(mine.agent, "run_tests_now", lambda: started.append(1) or "Done.")
        mine._fix_open = True
        mine.say_offer()
        url, offer = f"/api/coder/sessions/{ids[0]}/keep-fixing", {"id": mine._fix_id}
        other.busy = True
        answer = client.post(url, headers=owner, json=offer)
        assert answer.status_code == 409 and "Another conversation is working" in answer.json()["detail"] and not started
        other.busy = False
        assert client.post(url, headers=owner, json=offer).status_code == 200
        mine._thread.join(60)
        assert started == [1]
        for i in ids:
            client.delete(f"/api/coder/sessions/{i}", headers=owner)
