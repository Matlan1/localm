# SPDX-License-Identifier: AGPL-3.0-or-later
"""A job of the coder that starts or waits as the user chose: through the tool, over a
whole conversation, and at the question of the terminal."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

import localm.config as cfg
from localm.audit import SessionMode
from localm.plugins.builtin.jobs import cli as jobs_cli
from localm.plugins.builtin.jobs.scheduler import JobScheduler
from localm.plugins.builtin.jobs.store import Job, JobStore
from localm.plugins.coder import schedule_choices
from localm.plugins.coder.cli import job_prompt
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.schedules import Schedules
from localm.plugins.coder.tools import TOOL_REGISTRY, ToolResult
from tests.plugins.coder.test_schedule_job import _agent, _ask, jobs_plugin, proj  # noqa: F401


def _choose(value):
    cfg.update_config(lambda c: c.update(coder_schedules=value))


def _card(agent):
    return agent.schedules.get(agent.schedules.to_ask[-1].id)


def _read_a_page(agent):
    agent._result_block(SimpleNamespace(name="fetch_url", args={}), ToolResult.success("a page"))


def _go_on(agent, words="ok"):
    with patch.object(agent, "_call_llm", return_value="Fine."):
        agent.run_task(words)


@pytest.mark.parametrize("answer, programs, starts", [
    (None, False, False), ("ask", False, False), ("risky", False, True), ("risky", True, False), ("start", True, True)])
def test_a_job_starts_or_waits_as_the_user_chose(proj, answer, programs, starts):  # noqa: F811
    if answer:
        _choose(answer)
    agent = _agent(proj, Schedules())
    said = _ask(agent, programs=programs, when="every 30 minutes").output
    job, = JobStore().list()
    assert (job.enabled, job.waiting) == ((True, "") if starts else (False, "new"))
    assert ("turned on, as the user chose" in said, "switched off" in said) == (starts, not starts)
    card = _card(agent)
    assert (card["started"], card["why"], card["answer"]) == (
        starts, None, {"choice": answer or "ask", "of": "all", "chosen": answer is not None})
    if starts:
        assert "First run: to" in said
        assert not JobScheduler(JobStore()).due(job, time.time()), "its first run is a later one"


def test_a_job_that_can_cost_money_is_risky(proj):  # noqa: F811
    _choose("risky")
    with patch("localm.plugins.coder.schedules._paid_by", return_value="OpenAI"):
        _ask(_agent(proj, Schedules()))
    assert not JobStore().list()[0].enabled


@pytest.mark.parametrize("kwargs, owner", [({"mode": SessionMode.PRIVACY}, None), ({}, "a key's hash")])
def test_a_private_session_and_a_keys_session_always_wait(proj, kwargs, owner):  # noqa: F811
    _choose("start")
    agent = _agent(proj, Schedules(owner=owner), **kwargs)
    _ask(agent)
    card = _card(agent)
    assert (card["on"], card["started"], card["answer"]) == (False, False, None)


def test_a_page_that_was_read_counts_for_the_whole_conversation(proj):  # noqa: F811
    _choose("start")
    agent = _agent(proj, Schedules())
    _read_a_page(agent)
    _go_on(agent)
    _ask(agent)
    assert (_card(agent)["on"], _card(agent)["why"]) == (False, "outside")
    agent.reset()
    _ask(agent, task="Another one")
    assert _card(agent)["on"], "a new conversation"


@pytest.mark.parametrize("command, outside", [
    ("curl -s https://example.org/x", True), ("cd a && wget example.org", True), ("gh pr view 3", True),
    ("git -C sub pull", True), ("Invoke-WebRequest example.org", True), ("curl http://localhost:5173/", False),
    ("curl http://127.0.0.1:80/; curl example.org", True), ("python -m pytest", False), ("git status", False),
    ("npm run fetch", False), ("ls curls", False),
    # The host decides, not the word somewhere in the command.
    ("curl https://example.org/localhost-guide", True), ("curl https://localhost.example.org/", True),
    ("curl http://127.0.0.1.example.org/", True), ("curl http://localhost@example.org/", True),
    ("curl 'http://example.org\\@localhost/'", True), ("curl -H 'Host: localhost' example.org", True),
    ("curl -x http://127.0.0.1:8080 example.org", True), ("gh search issues localhost", True),
    ("curl -O example.org/a localhost:80/b", True), ("wget -m example.org localhost", True),
    ("curl --url=example.org localhost", True), ("curl -K list.txt localhost", True),
    ("curl localhost/a > out.txt example.org", True), ("curl localhost & curl example.org", True),
    ("curl localhost/$(curl example.org)", True), ("curl 'localhost'example.org", True),
    ("curl -sS -X POST -H 'Accept: a/b' -d '{\"a\": 1}' http://localhost:8000/v1 -o out.json", False),
    ("curl -s http://[::1]:8000/x > out.json 2>&1", False), ("iwr -Uri http://localhost:3000 -UseBasicParsing", False),
    ("curl -i http://localhost:8000/", False), ("curl -I http://localhost:8000/", False),
    ("curl -s -o out.json -w '%{http_code}' http://localhost:8000/", False), ("curl -i example.org", True),
    ("curl -w '%{http_code}' example.org", True), ("wget -i list.txt localhost", True),
    ("curl localhost:3000/health", False), ("grep -r http src", False),
    ("git submodule update --init", True), ("git remote update", True), ("git remote -v", False),
    ("Start-BitsTransfer -Source x -Destination y", True)])
def test_a_command_that_reads_from_the_network_counts_as_outside_content(proj, command, outside):  # noqa: F811
    agent = _agent(proj, Schedules())
    agent._result_block(SimpleNamespace(name="run_shell", args={"command": command}), ToolResult.success("text"))
    assert agent._read_outside is outside
    assert agent._untrusted_in_context is False, "what asks again before a tool is not changed by it"


@pytest.mark.parametrize("answer, outside", [(False, False), (True, True)])
def test_a_command_the_user_refused_brought_nothing(proj, monkeypatch, answer, outside):  # noqa: F811
    agent = _agent(proj, Schedules(), auto_approve=False, confirm_handler=lambda *a, **k: answer)
    monkeypatch.setitem(TOOL_REGISTRY, "run_shell", replace(
        TOOL_REGISTRY["run_shell"], fn=lambda *a, **k: ToolResult.success("text")))
    call = ToolCall(name="run_shell", args={"command": "curl -s https://example.org/x"}, raw="", start=0, end=0)
    agent._result_block(call, agent._execute_tool(call, interactive=False))
    assert agent._read_outside is outside


@pytest.mark.parametrize("call, untrusted", [
    (("fetch_url", {}), True), (("run_shell", {"command": "curl example.org"}), False)])
def test_what_a_sub_agent_read_counts_for_the_session(proj, call, untrusted):  # noqa: F811
    agent, child = _agent(proj, Schedules()), _agent(proj)
    child.parent = agent
    child._result_block(SimpleNamespace(name=call[0], args=call[1]), ToolResult.success("a page"))
    assert (agent._read_outside, agent._untrusted_in_context) == (True, untrusted)


@pytest.mark.parametrize("left", ["todos", "job", None])
def test_a_cleared_conversation_forgets_the_page_only_when_nothing_of_it_is_left(proj, monkeypatch, left):  # noqa: F811
    agent = _agent(proj, Schedules())
    _read_a_page(agent)
    if left == "todos":
        agent.set_todos([{"content": "from the page", "status": "pending"}])
    from localm.plugins.coder import background
    monkeypatch.setattr(background, "get_registry", lambda: SimpleNamespace(
        list_status=lambda owner: [{"id": "agent_1"}] if left == "job" else []))
    agent.reset()
    assert agent._read_outside is (left is not None)


@pytest.mark.parametrize("read, older, why", [(True, False, "outside"), (False, False, None), (False, True, "outside")])
def test_a_continued_conversation_knows_whether_a_page_was_read(proj, read, older, why):  # noqa: F811
    _choose("start")
    before = _agent(proj, Schedules())
    if read:
        _read_a_page(before)
    _go_on(before, "hello")
    assert before.save_checkpoint()
    data = before.load_checkpoint()
    if older:
        del data["read_outside"]
    agent = _agent(proj, Schedules())
    agent.resume_checkpoint(json.loads(json.dumps(data)))
    _ask(agent)
    assert (_card(agent)["on"], _card(agent)["why"]) == (why is None, why)


@pytest.mark.parametrize("read, left, outside", [(True, True, True), (True, False, False), (False, True, False)])
def test_another_conversation_keeps_the_page_while_an_agent_can_still_bring_it(proj, monkeypatch, read, left, outside):  # noqa: F811
    older = _agent(proj, Schedules())
    _go_on(older, "hello")
    assert older.save_checkpoint()
    agent = _agent(proj, Schedules())
    if read:
        _read_a_page(agent)
    from localm.plugins.coder import background
    monkeypatch.setattr(background, "get_registry", lambda: SimpleNamespace(
        list_status=lambda owner: [{"id": "agent_1"}] if left else []))
    agent.resume_checkpoint(older.load_checkpoint())
    assert agent._read_outside is outside


@pytest.mark.parametrize("way", ["page", "terminal"])
def test_every_way_to_turn_a_job_on_turns_off_the_same_one_with_other_rights(proj, way):  # noqa: F811
    _choose("start")
    agent = _agent(proj, Schedules())
    _ask(agent, name="Small")
    _ask(agent, name="Another", task="Something else")
    _ask(agent, name="Large", programs=True)
    large = _card(agent)["id"]
    job = JobStore().get(large)
    JobStore().add(Job(name="Chat", prompt=job.prompt, cwd=job.cwd, schedule_kind=job.schedule_kind, schedule=job.schedule))
    if way == "page":
        JobStore().update(large, enabled=True)
    else:
        done = CliRunner().invoke(jobs_cli.main, ["enable", large])
        assert done.exit_code == 0 and "(Small): it does the same at the same times." in done.output, done.output
        assert "Another" not in done.output
    assert {j.name: j.enabled for j in JobStore().list()} == {"Small": False, "Another": True, "Large": True, "Chat": True}


def test_the_terminal_shows_and_drops_the_answer_of_a_folder(proj):  # noqa: F811
    def said(*args):
        done = CliRunner().invoke(jobs_cli.main, ["answers", *args])
        assert done.exit_code == 0, done.output
        return done.output
    _choose("ask")
    schedule_choices.choose(proj, "start")
    assert "all folders: ask" in said() and f"{proj}: start" in said()
    assert str(proj) not in said("--forget", str(proj))
    assert schedule_choices.folders() == []
    schedule_choices.answers_file().write_text("{", encoding="utf-8")
    assert str(schedule_choices.answers_file()) in said("--forget", str(proj)), "the way out is named"


def test_other_rights_than_a_job_that_is_on_always_wait(proj):  # noqa: F811
    _choose("start")
    agent = _agent(proj, Schedules())
    _ask(agent, name="Small")
    _ask(agent, name="Large", programs=True)
    card = _card(agent)
    assert (card["on"], card["replaces"]) == (False, "Small")
    assert [j.name for j in JobStore().list() if j.enabled] == ["Small"]
    assert agent.schedules.turn(card["id"], True)["on"]
    assert {j.name: j.enabled for j in JobStore().list()} == {"Small": False, "Large": True}
    assert agent.schedules.turn(card["id"], False)["replaces"] is None, "the other one is off by now"


def test_a_job_the_user_turned_off_and_on_did_not_start_without_asking(proj):  # noqa: F811
    _choose("start")
    agent = _agent(proj, Schedules())
    _ask(agent)
    card = _card(agent)
    assert card["started"] and not agent.schedules.turn(card["id"], False)["started"]
    assert not agent.schedules.turn(card["id"], True)["started"]


def _terminal(monkeypatch, capsys, agent, *answers):
    asked, left = [], iter(answers)
    monkeypatch.setattr(job_prompt, "_read", lambda prompt: (asked.append(prompt), next(left, ""))[1])
    monkeypatch.setattr(job_prompt, "_localm_open", lambda: False)
    job_prompt.ask_schedules(agent)
    assert next(left, "all read") == "all read"
    return asked, " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("answers, folder, everything", [
    (("y", "s", "f"), "start", "ask"), (("y", "r", "a"), None, "risky"), (("y", "y", "a"), None, "ask"),
    (("y", ""), None, "ask"), (("y", "s", ""), None, "ask")])
def test_the_terminal_asks_once_about_the_next_time(proj, monkeypatch, capsys, answers, folder, everything):  # noqa: F811
    agent = _agent(proj, Schedules())
    _ask(agent)
    _asked, said = _terminal(monkeypatch, capsys, agent, *answers)
    saved = answers[-1] in ("a", "f")
    assert ("Saved. It counts from the next job on." in said) is saved
    assert [f["choice"] for f in schedule_choices.folders()] == ([folder] if folder else [])
    assert cfg.load_config()["coder_schedules"] == everything
    assert schedule_choices.answer(proj)["chosen"] is saved


def test_the_terminal_tells_what_started_and_why_one_waits(proj, monkeypatch, capsys):  # noqa: F811
    _choose("start")
    agent = _agent(proj, Schedules())
    _ask(agent, name="First")
    asked, said = _terminal(monkeypatch, capsys, agent)
    assert not asked and "New scheduled job: First" in said and "Started without asking. First run: " in said
    assert "this window alone does not start it" in said
    _read_a_page(agent)
    _ask(agent, name="Second", task="Another one")
    asked, said = _terminal(monkeypatch, capsys, agent, "")
    assert len(asked) == 1 and "may have read a web page" in said
    _ask(agent, name="Third", programs=True)
    assert 'Takes the place of the job "First"' in _terminal(monkeypatch, capsys, agent, "")[1]
