# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a project's ``.localcoder/config.toml`` demands holds wherever a session starts: on
the terminal, the page, over MCP and in a scheduled job."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from localm.plugins.coder import hook_trust
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.demands import code_tools, project_demands
from localm.plugins.coder.hooks import ToolHooks
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.project_config import ProjectConfigUnreadable
from localm.plugins.coder.runner import resolve_task_config
from tests.test_coder_sessions_closed_on_exit import _OWNER, _coder_app

ASKS = 'always_confirm = ["write_file"]\n'


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(hook_trust, "_SESSION", {})


def _project(tmp_path, text, name="project"):
    folder = tmp_path / name
    (folder / ".localcoder").mkdir(parents=True)
    (folder / ".localcoder" / "config.toml").write_text(text, encoding="utf-8")
    return folder


class _Backend:
    model = "m"


def _agent(cwd, **kw):
    return Agent(_Backend(), cwd=cwd, auto_approve=True, self_verify=False, **kw)


def _writes(agent) -> bool:
    return agent._execute_tool(ToolCall(name="write_file", args={"path": "a.txt", "content": "x"},
                                        raw="", start=0, end=0), False).ok


def test_every_value_is_read_and_a_wrong_one_is_named(tmp_path):
    demands = project_demands(_project(tmp_path, 'max_turns = 12\ntemperature = 1\nseed = 0\n'))
    assert demands.values == {"max_turns": 12, "temperature": 1.0, "seed": 0}
    assert not demands.mistakes and not demands.notes()

    wrong = project_demands(_project(tmp_path, 'max_turns = -1\nmax_tokens = "x"\ntemperature = nan\n'
                                     'seed = true\nrepeat_penalty = []\n', "wrong"))
    assert wrong.values == {} and len(wrong.mistakes) == 5
    assert any("max_tokens is not used: it must be a whole number" in m for m in wrong.mistakes)
    assert resolve_task_config(tmp_path / "wrong").gen_kw == {}

    parts = project_demands(_project(tmp_path, "max_tokens = 1.7\nseed = 2.5\nmax_turns = 3.5\n", "parts"))
    assert parts.values == {} and len(parts.mistakes) == 3
    whole = project_demands(_project(tmp_path, 'max_tokens = 512.0\nseed = "-7"\n', "whole"))
    assert whole.values == {"max_tokens": 512, "seed": -7} and not whole.mistakes


@pytest.mark.parametrize("text, names, said", [
    ('always_confirm = "run_shell"\n', {"run_shell"}, ""),
    ('always_confirm = ["run_shel"]\n', {"run_shel"}, "Did you mean run_shell?"),
    ('always_confirm = ["mcp_shop_buy", "plugin_a_b"]\n', {"mcp_shop_buy", "plugin_a_b"}, ""),
    ("always_confirm = 5\n", None, "must be a list"),
    ("always_confirm = false\n", None, "must be a list"),
    ('always_confirm = ["@executes_project_code"]\n', None, ""),
])
def test_mistakes_in_always_confirm_are_said(tmp_path, text, names, said):
    demands = project_demands(_project(tmp_path, text))
    assert demands.always_confirm == (code_tools() if names is None else names)
    assert (said in " ".join(demands.mistakes)) if said else not demands.mistakes


def test_only_real_tools_are_said_to_ask(tmp_path):
    asks = "In this project the coder asks before each use of: "
    one = project_demands(_project(tmp_path, 'always_confirm = ["run_shel", "write_file", "mcp_shop_buy"]\n'))
    assert one.notes()[0] == asks + "mcp_shop_buy, write_file."
    none = project_demands(_project(tmp_path, 'always_confirm = ["run_shel"]\n', "none"))
    assert len(none.notes()) == 1 and asks not in none.notes()[0]


def test_a_file_that_cannot_be_read_makes_every_code_tool_ask(tmp_path):
    broken = _project(tmp_path, 'always_confirm = ["write_file"\n')
    with pytest.raises(ProjectConfigUnreadable):
        project_demands(broken)
    agent = _agent(broken)
    assert "run_shell" in agent.always_confirm and "could not be read" in agent.demand_notes[0]


def test_the_tools_that_ask_change_with_the_folder(tmp_path):
    first, second = _project(tmp_path, ASKS), _project(tmp_path, 'always_confirm = ["edit_file"]\n', "b")
    agent = _agent(first, always_confirm={"git_push"})
    assert not _writes(agent)
    agent.set_cwd(second)
    assert agent.always_confirm == {"git_push", "edit_file"} and _writes(agent)
    assert "edit_file" in agent.demand_notes[0]
    agent.set_cwd(tmp_path)
    assert agent.always_confirm == {"git_push"} and agent.demand_notes == []


def test_the_persons_own_choice_outlives_a_folder_that_asked_for_the_same(tmp_path):
    from localm.plugins.coder.agent.constants import EXECUTES_PROJECT_CODE
    first = _project(tmp_path, 'always_confirm = ["@executes_project_code"]\n')
    agent = _agent(first, always_confirm={EXECUTES_PROJECT_CODE})
    agent.set_cwd(tmp_path)
    assert agent.always_confirm == {EXECUTES_PROJECT_CODE}


def test_a_tool_that_only_reads_asks_too(tmp_path):
    project = _project(tmp_path, 'always_confirm = ["read_file"]\n')
    (project / "a.txt").write_text("x", encoding="utf-8")
    read = ToolCall(name="read_file", args={"path": "a.txt"}, raw="", start=0, end=0)
    agent = _agent(project)
    assert not agent._execute_tool(read, False).ok
    agent.set_cwd(tmp_path)
    assert agent._execute_tool(ToolCall(name="read_file", args={"path": "project/a.txt"}, raw="",
                                        start=0, end=0), False).ok


def test_the_languages_change_with_the_folder(tmp_path):
    first = _project(tmp_path, 'language = "python"\n')
    second = _project(tmp_path, 'language = "go"\n', "b")
    agent = _agent(first)
    assert agent.language_context.settings.config_languages
    before = agent.language_context.settings.config_languages
    agent.set_cwd(second)
    after = agent.language_context.settings.config_languages
    assert after and after != before


def _open(client, cwd, **body):
    return client.post("/api/coder/sessions", headers=_OWNER,
                       json={"cwd": str(cwd), "mode": "privacy", "auto_approve": True, **body})


def test_the_page_follows_the_project(tmp_path, monkeypatch, close_coder_sessions):
    app, _home = _coder_app(tmp_path, monkeypatch)
    project = _project(tmp_path, ASKS + "max_turns = 7\ntemperature = 0.3\nrepeat_penalty = 1.2\nseed = 5\n")
    with TestClient(app) as client:
        answer = _open(client, project)
        assert answer.status_code == 200, answer.text
        agent = app.state.coder_sessions.get(answer.json()["id"]).agent
        assert "write_file" in agent.always_confirm and agent.max_turns == 7
        assert {k: agent.gen_kwargs[k] for k in ("temperature", "repeat_penalty", "seed")} == {
            "temperature": 0.3, "repeat_penalty": 1.2, "seed": 5}
        assert any("the coder asks before each use of: write_file" in n for n in answer.json()["notes"])

        typed = _open(client, project, max_turns=0, temperature=1.5, seed=9)
        agent = app.state.coder_sessions.get(typed.json()["id"]).agent
        assert agent.max_turns == 0 and agent.gen_kwargs["temperature"] == 1.5
        assert agent.gen_kwargs["seed"] == 9 and "write_file" in agent.always_confirm

        shown = client.get("/api/coder/languages", headers=_OWNER, params={"cwd": str(project)}).json()
        assert shown["project"]["max_turns"] == 7

        plain = tmp_path / "plain"
        plain.mkdir()
        agent = app.state.coder_sessions.get(_open(client, plain).json()["id"]).agent
        assert agent.max_turns == 40 and not agent.always_confirm

        broken = _project(tmp_path, "max_turns = [\n", "broken")
        form = client.get("/api/coder/languages", headers=_OWNER, params={"cwd": str(broken)}).json()
        assert form["notes"][0].startswith("Project config could not be read") and form["project"] == {}
        refused = _open(client, broken)
        assert refused.status_code == 400
        assert refused.json()["detail"].startswith("Project config could not be read")


@pytest.fixture
def job(monkeypatch):
    """Runs a job whose agent writes a file; answers its result and the agent."""
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    from localm.plugins.coder.backends.http import HTTPBackend
    monkeypatch.setattr(runner, "_coder_backend", lambda _job: HTTPBackend(
        "http://127.0.0.1:1/v1", "m", api_key="x", gate_mode="privacy"))
    seen = []

    def run_task(self, _prompt):
        seen.append(self)
        self.last_run_ok = _writes(self)
        return "done"
    monkeypatch.setattr(Agent, "run_task", run_task)
    monkeypatch.setattr(Agent, "last_run_ok", True, raising=False)

    def run(cwd):
        result = runner.run_job(Job(name="j", task_kind="coder", prompt="x", cwd=str(cwd)), engine=None)
        return result, (seen.pop() if seen else None)
    return run


def test_a_job_does_not_use_a_tool_that_must_ask_and_names_it(tmp_path, job):
    result, _agent_ = job(_project(tmp_path, ASKS))
    assert result["status"] == "error" and "write_file" in result["error"]
    assert "needs a confirmation" in result["error"]


@pytest.mark.parametrize("text, turns, trusted", [
    ("max_turns = 5\n", 5, False), ("max_turns = 400\n", 40, False), ("max_turns = 0\n", 40, False),
    ('max_turns = 400\nverify = "true"\n', 40, False), ('max_turns = 400\nverify = "true"\n', 400, True),
])
def test_only_a_trusted_project_gives_a_job_more_turns(tmp_path, job, text, turns, trusted):
    project = _project(tmp_path, text)
    if trusted:
        ToolHooks.load(project).remember_trust()
    _result, agent = job(project)
    assert agent.max_turns == turns


def test_a_job_says_a_mistake(tmp_path, job):
    result, _agent_ = job(_project(tmp_path, 'temperature = "hot"\n'))
    assert "temperature is not used" in result["output"]
