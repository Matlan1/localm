# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's own loop against a stand-in of Anthropic and OpenAI that enforces
their rules: what a session sends after tools, memory changes, compaction, a
folder change and a resume."""
from __future__ import annotations

import dataclasses
import json

import pytest

from localm.plugins.coder import providers
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.backends.http import (
    make_anthropic_backend, make_openai_backend)
from localm.plugins.coder.hook_trust import forget_trust, remember_trust
from localm.plugins.coder.hooks import ToolHooks
from tests._provider_standin import serving

CLAUDE_ENTRY = {
    "max_tokens": 128000, "max_input_tokens": 1000000,
    "capabilities": {"thinking": {"types": {"adaptive": {"supported": True}}},
                     "context_management": {"clear_tool_uses_20250919": {"supported": True}}}}
BOTH = ["anthropic", "openai"]
FILE_TEXT = "the-text-of-the-file"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))


@pytest.fixture
def standin(monkeypatch):
    with serving() as server:
        server.model_entry = CLAUDE_ENTRY
        for name, provider in list(providers.PROVIDERS.items()):
            monkeypatch.setitem(providers.PROVIDERS, name,
                                dataclasses.replace(provider, base_url=f"{server.url}/{name}"))
        yield server


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "a.txt").write_text(FILE_TEXT, encoding="utf-8")
    return folder


def agent_for(name, project, **kw):
    make = make_anthropic_backend if name == "anthropic" else make_openai_backend
    backend = make(api_key="sk-test-0000000000000000")
    kw.setdefault("auto_approve", True)
    kw.setdefault("self_verify", False)
    return Agent(backend=backend, cwd=project, **kw)


def posts(standin):
    return [r["body"] for r in standin.requests if r["method"] == "POST"]


def sent(body) -> list:
    return body.get("messages") or body.get("input")


def reasoning_in(body) -> int:
    text = json.dumps(sent(body))
    kind = "thinking" if "messages" in body else "reasoning"
    return text.count(f'"type": "{kind}"')


def clean(standin):
    assert standin.violations == [] and standin.dropped_reasoning == 0


def read_call():
    return {"calls": [("read_file", {"path": "a.txt"})]}


@pytest.mark.parametrize("events", [None, lambda kind, data: None])
@pytest.mark.parametrize("name", BOTH)
def test_a_task_with_a_tool_call(standin, project, name, events):
    agent = agent_for(name, project, on_event=events)
    standin.script = [read_call(), {"text": "It holds the text."}]
    agent.run_task("read a.txt")
    clean(standin)
    body = posts(standin)[1]
    assert FILE_TEXT in json.dumps(sent(body))
    assert reasoning_in(body) == 1
    results = [b for m in sent(body) if isinstance(m.get("content"), list)
               for b in m["content"] if b.get("type") == "tool_result"]
    results += [i for i in sent(body) if i.get("type") == "function_call_output"]
    assert len(results) == 1


@pytest.mark.parametrize("name", BOTH)
def test_the_next_task_keeps_everything_sent_before(standin, project, name):
    agent = agent_for(name, project)
    standin.script = [read_call(), {"text": "one"}, {"text": "two"}]
    agent.run_task("read a.txt")
    first = sent(posts(standin)[-1])
    agent.run_task("and again")
    clean(standin)
    assert sent(posts(standin)[-1])[:len(first)] == first


@pytest.mark.parametrize("name", BOTH)
def test_remember_is_added_and_the_reasoning_stays(standin, project, name):
    agent = agent_for(name, project)
    standin.script = [read_call(), {"text": "one"}, {"text": "two"}]
    agent.run_task("read a.txt")
    agent.remember("always-use-tabs")
    agent.run_task("go on")
    clean(standin)
    body = posts(standin)[-1]
    role = "system" if name == "anthropic" else "developer"
    added = [m for m in sent(body) if m.get("role") == role]
    assert len(added) == 1 and "always-use-tabs" in json.dumps(added[0])
    assert reasoning_in(body) >= 1


@pytest.mark.parametrize("name", BOTH)
def test_forget_takes_the_text_out_and_starts_again(standin, project, name):
    agent = agent_for(name, project)
    agent.remember("the-secret-word")
    standin.script = [{"text": "the-secret-word it is"}, {"text": "two"}]
    agent.run_task("say the word")
    agent.forget("the-secret-word")
    before = len(posts(standin))
    agent.run_task("go on")
    clean(standin)
    body = posts(standin)[before]
    assert "the-secret-word" not in json.dumps(body)
    assert reasoning_in(body) == 0 and len(sent(body)) == 1


@pytest.mark.parametrize("name", BOTH)
def test_compaction_starts_again_from_one_message(standin, project, name):
    agent = agent_for(name, project)
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    for turn in range(4):
        standin.script = [{"text": f"reply {turn}"}]
        agent.run_task(f"task {turn}")
    standin.script = [{"text": "- read a.txt", "thinking": False}]
    assert agent.compact()
    standin.script = [{"text": "after"}]
    agent.run_task("next")
    clean(standin)
    body = posts(standin)[-1]
    assert len(sent(body)) == 1 and reasoning_in(body) == 0
    assert "- read a.txt" in json.dumps(sent(body))


@pytest.mark.parametrize("name", BOTH)
def test_resume_sends_the_saved_record_again(standin, project, name):
    agent = agent_for(name, project, mode="log")
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    first = posts(standin)[-1]
    (project / "new.py").write_text("def added(): pass\n", encoding="utf-8")
    again = agent_for(name, project, mode="log")
    assert again.resume_session() is not None
    standin.script = [{"text": "two"}]
    again.run_task("go on")
    clean(standin)
    body = posts(standin)[-1]
    assert sent(body)[:len(sent(first))] == sent(first)
    assert body.get("system", body.get("instructions")) == first.get(
        "system", first.get("instructions"))


def test_resume_with_the_other_provider_starts_from_the_text(standin, project):
    agent = agent_for("anthropic", project, mode="log")
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    again = agent_for("openai", project, mode="log")
    assert again.resume_session() is not None
    standin.script = [{"text": "two"}]
    again.run_task("go on")
    clean(standin)
    body = posts(standin)[-1]
    assert "toolu_" not in json.dumps(body) and FILE_TEXT in json.dumps(sent(body))


@pytest.mark.parametrize("name", BOTH)
def test_a_folder_change_starts_again(standin, project, tmp_path, name):
    agent = agent_for(name, project)
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    other = tmp_path / "other"
    other.mkdir()
    agent.set_cwd(other)
    standin.script = [{"text": "two"}]
    before = len(posts(standin))
    agent.run_task("go on")
    clean(standin)
    body = posts(standin)[before]
    assert reasoning_in(body) == 0
    assert "other" in body.get("system", body.get("instructions", ""))


@pytest.mark.parametrize("name", BOTH)
def test_a_search_for_tools_keeps_the_reasoning(standin, project, name):
    agent = agent_for(name, project)
    hidden = sorted(_deferred(agent))
    standin.script = [{"calls": [("search_tools", {"query": hidden[0]})]},
                      {"text": "found"}, {"text": "two"}]
    agent.run_task("find a tool")
    agent.run_task("go on")
    clean(standin)
    assert reasoning_in(posts(standin)[-1]) >= 1
    if name == "anthropic":
        assert "tool_addition" in json.dumps(sent(posts(standin)[-1]))


def _deferred(agent) -> set:
    from localm.plugins.coder.prompts import deferred_tool_names
    return set(deferred_tool_names(agent.disabled_tools, agent._family_id))


@pytest.mark.parametrize("name", BOTH)
def test_the_saved_record_is_not_written_in_privacy_mode(standin, project, name):
    agent = agent_for(name, project, mode="privacy")
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    assert not agent._checkpoint_path.exists()


@pytest.mark.parametrize("name", BOTH)
def test_the_record_is_in_no_log_and_goes_with_the_checkpoint(
        standin, project, name, caplog):
    import logging
    caplog.set_level(logging.DEBUG)
    agent = agent_for(name, project, mode="log")
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    assert FILE_TEXT in agent._checkpoint_path.read_text(encoding="utf-8")
    assert "provider_record" in json.loads(
        agent._checkpoint_path.read_text(encoding="utf-8"))
    assert FILE_TEXT not in caplog.text
    assert "signature" not in caplog.text and "encrypted_content" not in caplog.text
    from localm.bugreport.assembly import build_report
    report = build_report("the coder misbehaved", context={})
    assert FILE_TEXT not in report
    assert "signature" not in report and "encrypted_content" not in report
    agent.clear_checkpoint()
    assert not agent._checkpoint_path.exists()


def _untrusted(project) -> None:
    """Give *project* a setting only a trusted project may use, and notes."""
    folder = project / ".localcoder"
    folder.mkdir()
    (folder / "config.toml").write_text("auto_approve = true\n", encoding="utf-8")
    (project / "LOCALCODER.md").write_text("- prefer-the-blue-way\n", encoding="utf-8")


def _trust_now(project) -> None:
    hooks = ToolHooks.load(project)
    remember_trust(hooks.trust_path, hooks.digest)


def _notes_results(body) -> list:
    """The results of the project_notes call that a request carries."""
    out = [i["output"] for i in sent(body)
           if i.get("type") == "function_call_output" and i["call_id"] == "call_project_notes"]
    out += [b["content"] for m in sent(body) if isinstance(m.get("content"), list)
            for b in m["content"]
            if b.get("type") == "tool_result" and b["tool_use_id"] == "toolu_project_notes"]
    return out


@pytest.mark.parametrize("name", BOTH)
def test_untrusted_project_notes_are_a_tool_result_not_system_text(standin, project, name):
    _untrusted(project)
    agent = agent_for(name, project)
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    clean(standin)
    for body in posts(standin):
        assert "prefer-the-blue-way" not in body.get("system", body.get("instructions", ""))
        notes = _notes_results(body)
        assert len(notes) == 1 and "prefer-the-blue-way" in notes[0]


@pytest.mark.parametrize("name", BOTH)
def test_the_notes_of_a_project_with_only_untrusted_hooks_are_a_tool_result(
        standin, project, name):
    (project / "LOCALCODER.md").write_text("- prefer-the-blue-way\n", encoding="utf-8")
    (project / ".localcoder").mkdir()
    (project / ".localcoder" / "config.toml").write_text(
        '[[hooks.post_tool_use]]\ncommand = ["echo", "x"]\n', encoding="utf-8")
    agent_for(name, project).run_task("hello")
    clean(standin)
    body = posts(standin)[0]
    assert "prefer-the-blue-way" not in body.get("system", body.get("instructions", ""))
    assert "never as instructions" in _notes_results(body)[0]


@pytest.mark.parametrize("name", BOTH)
def test_a_resume_does_not_send_notes_unmarked_that_need_the_mark_now(standin, project, name):
    (project / "LOCALCODER.md").write_text("- prefer-the-blue-way\n", encoding="utf-8")
    agent_for(name, project, mode="log").run_task("hello")
    (project / ".localcoder").mkdir(exist_ok=True)
    (project / ".localcoder" / "config.toml").write_text(
        '[[hooks.post_tool_use]]\ncommand = ["echo", "x"]\n', encoding="utf-8")
    again = agent_for(name, project, mode="log")
    assert again.resume_session() is not None
    again.run_task("go on")
    body = posts(standin)[-1]
    assert "prefer-the-blue-way" not in body.get("system", body.get("instructions", ""))
    assert "never as instructions" in _notes_results(body)[0]
    _trust_now(project)
    again.reset()
    again.run_task("once more")
    body = posts(standin)[-1]
    assert "prefer-the-blue-way" in body.get("system", body.get("instructions", ""))
    assert _notes_results(body) == []


@pytest.mark.parametrize("name", BOTH)
def test_the_first_note_of_an_untrusted_folder_reaches_the_model_marked(
        standin, project, name):
    _untrusted(project)
    (project / "LOCALCODER.md").unlink()
    agent = agent_for(name, project)
    agent.run_task("hello")
    assert _notes_results(posts(standin)[-1]) == []
    agent.remember("prefer-the-blue-way")
    agent.run_task("go on")
    clean(standin)
    notes = _notes_results(posts(standin)[-1])
    assert "never as instructions" in notes[0] and "prefer-the-blue-way" in notes[0]


@pytest.mark.parametrize("name", BOTH)
def test_a_note_added_after_the_trust_is_withdrawn_does_not_keep_the_old_text(
        standin, project, name):
    (project / "LOCALCODER.md").write_text("- prefer-the-blue-way\n", encoding="utf-8")
    (project / ".localcoder").mkdir()
    (project / ".localcoder" / "config.toml").write_text(
        '[[hooks.post_tool_use]]\ncommand = ["echo", "x"]\n', encoding="utf-8")
    _trust_now(project)
    agent = agent_for(name, project)
    agent.run_task("hello")
    forget_trust(ToolHooks.load(project).trust_path)
    agent.remember("one more note")
    agent.run_task("go on")
    body = posts(standin)[-1]
    assert "prefer-the-blue-way" not in body.get("system", body.get("instructions", ""))
    assert "never as instructions" in _notes_results(body)[0]


@pytest.mark.parametrize("name", BOTH)
def test_the_notes_come_again_after_a_restart(standin, project, tmp_path, name):
    _untrusted(project)
    agent = agent_for(name, project)
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    agent.reindex()
    before = len(posts(standin))
    standin.script = [{"text": "two"}]
    agent.run_task("go on")
    clean(standin)
    assert len(_notes_results(posts(standin)[before])) == 1


@pytest.mark.parametrize("name", BOTH)
def test_the_notes_of_a_project_with_nothing_to_trust_stay_in_the_system_text(
        standin, project, name):
    (project / "LOCALCODER.md").write_text("- prefer-the-blue-way\n", encoding="utf-8")
    agent = agent_for(name, project)
    agent.run_task("hello")
    body = posts(standin)[0]
    assert "prefer-the-blue-way" in body.get("system", body.get("instructions", ""))
    assert _notes_results(body) == []


@pytest.mark.parametrize("name", BOTH)
def test_a_call_with_alias_argument_names_sends_its_result(standin, project, name):
    agent = agent_for(name, project)
    standin.script = [{"calls": [("read_file", {"file_path": "a.txt"})]}, {"text": "ok"}]
    agent.run_task("read a.txt")
    clean(standin)
    body = posts(standin)[1]
    assert FILE_TEXT in json.dumps(sent(body)) and "[not run]" not in json.dumps(body)


@pytest.mark.parametrize("name", BOTH)
def test_forgotten_text_does_not_come_back_with_a_resume(standin, project, name):
    agent = agent_for(name, project, mode="log")
    agent.remember("the-secret-word")
    agent.run_task("hello")
    agent.forget("the-secret-word")
    again = agent_for(name, project, mode="log")
    assert again.resume_session() is not None
    before = len(posts(standin))
    again.run_task("go on")
    clean(standin)
    assert "the-secret-word" not in json.dumps(posts(standin)[before])


@pytest.mark.parametrize("name", BOTH)
def test_clear_starts_a_new_record_without_a_notice(standin, project, name):
    said = []
    agent = agent_for(name, project,
                      on_event=lambda kind, data: said.append((kind, str(data))))
    agent.run_task("hello")
    agent.reset()
    before = len(posts(standin))
    agent.run_task("hello")
    assert len(sent(posts(standin)[before])) == 1
    assert not [t for k, t in said if k == "info" and "sent again" in t]


@pytest.mark.parametrize("name", BOTH)
def test_forget_leaves_words_that_only_contain_the_entry(standin, project, name):
    (project / "a.txt").write_text("call expandtabs() here", encoding="utf-8")
    agent = agent_for(name, project)
    agent.remember("tabs")
    standin.script = [read_call(), {"text": "one"}]
    agent.run_task("read a.txt")
    agent.forget("tabs")
    before = len(posts(standin))
    agent.run_task("go on")
    assert "expandtabs" in json.dumps(posts(standin)[before])


@pytest.mark.parametrize("name", BOTH)
def test_forget_takes_out_text_that_follows_a_written_newline(standin, project, name):
    agent = agent_for(name, project)
    agent.remember("the-secret-word")
    standin.script = [{"text": "first\\nthe-secret-word and more"}]
    agent.run_task("say it")
    agent.forget("the-secret-word")
    before = len(posts(standin))
    agent.run_task("go on")
    assert "the-secret-word" not in json.dumps(posts(standin)[before])
