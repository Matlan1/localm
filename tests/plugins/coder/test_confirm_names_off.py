# SPDX-License-Identifier: AGPL-3.0-or-later
"""A yes to a change that takes tools off the project's ``always_confirm`` takes them off: the
question names them, and nothing keeps them in force afterwards."""

from __future__ import annotations

import threading

import pytest

from localm.plugins.coder import hook_trust, kept_asks, kept_page
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.demands import names_off_note, project_demands
from localm.plugins.coder.display import names_off
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.sessions import CoderSession
from tests.plugins.coder.test_project_demands import _agent, _Backend, _project

CONFIG = ".localcoder/config.toml"
LIST = 'always_confirm = ["write_file", "edit_file", "git_push"]\n'
LESS = 'always_confirm = ["git_push"]\n'
ALL = {"write_file", "edit_file", "git_push"}
GONE = ["edit_file", "write_file"]
PATCH = f"--- a/{CONFIG}\n+++ b/{CONFIG}\n@@ -1 +1 @@\n-{LIST}+{LESS}"
WAYS = [
    ("write_file", {"path": CONFIG, "content": LESS}),
    ("edit_file", {"path": CONFIG, "old": '"write_file", "edit_file", ', "new": ""}),
    ("edit_files", {"edits": [{"path": CONFIG, "old": '"write_file", ', "new": ""},
                              {"path": CONFIG, "old": '"edit_file", ', "new": ""}]}),
    ("patch_file", {"path": CONFIG, "diff": PATCH}),
]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(hook_trust, "_SESSION", {})
    monkeypatch.setattr(kept_asks, "_HERE", {})


def _does(agent, name, interactive=False, **args):
    config = agent.cwd / CONFIG
    agent._shown_messages = [{"role": "user", "content": config.read_text(encoding="utf-8") if config.is_file() else ""}]
    return agent._execute_tool(ToolCall(name=name, args=args, raw="", start=0, end=0), interactive)


class _Person:
    """Answers each question with *yes* and notes the tools it named; *says* False is a
    handler that does not show them. *meanwhile* runs while a question waits."""

    def __init__(self, yes=True, says=True, meanwhile=None):
        self.yes, self.says, self.meanwhile, self.named = yes, says, meanwhile, []

    def __call__(self, call):
        names = names_off()
        self.named.append(names.tools if names else None)
        if names and self.says:
            names.said = True
        if self.meanwhile:
            self.meanwhile()
        return self.yes


def _asked(root, **kw):
    person = _Person(**kw)
    return _agent(root, mode=SessionMode.LOG, confirm_handler=person), person


@pytest.mark.parametrize("name, args", WAYS)
def test_a_yes_takes_them_off(tmp_path, name, args):
    root = _project(tmp_path, LIST)
    agent, person = _asked(root)
    if name in ("edit_files", "patch_file"):
        agent.always_confirm.add(name)
    done = _does(agent, name, **args)
    assert done.ok, done.output
    assert person.named == [GONE]
    assert agent.kept_asks == set() and agent._gone_asks == set() and kept_asks.kept(root) == set()
    assert project_demands(root).always_confirm == {"git_push"}
    assert not {"write_file", "edit_file"} & agent.always_confirm and "git_push" in agent.always_confirm
    assert _does(agent, "write_file", path="a.txt", content="x").ok and len(person.named) == 1


def test_a_replacement_in_many_files_names_them_too(tmp_path):
    root = _project(tmp_path, LIST)
    agent, person = _asked(root)
    agent.always_confirm.add("search_replace")
    done = _does(agent, "search_replace", pattern='"write_file", "edit_file", ', replacement="",
                 glob=".localcoder/*.toml")
    assert done.ok, done.output
    assert (root / CONFIG).read_text(encoding="utf-8") == LESS
    assert person.named == [GONE] and kept_asks.kept(root) == set()


def test_a_no_leaves_everything(tmp_path):
    root = _project(tmp_path, LIST)
    agent, person = _asked(root, yes=False)
    assert not _does(agent, "write_file", path=CONFIG, content=LESS).ok
    assert person.named == [GONE] and ALL <= agent.always_confirm
    (root / CONFIG).write_text(LESS, encoding="utf-8")
    agent._look_at_list()
    assert agent.kept_asks == set(GONE)


def test_a_yes_of_somebody_who_was_not_told_does_not_count(tmp_path):
    root = _project(tmp_path, LIST)
    agent, _ = _asked(root, says=False)
    assert _does(agent, "write_file", path=CONFIG, content=LESS).ok
    assert agent.kept_asks == set(GONE) and ALL <= agent.always_confirm


def test_what_another_program_takes_off_meanwhile_is_kept(tmp_path):
    root = _project(tmp_path, LIST)
    agent, person = _asked(root, meanwhile=lambda: (root / CONFIG).write_text(
        'always_confirm = ["write_file", "edit_file"]\n', encoding="utf-8"))
    assert _does(agent, "edit_file", path=CONFIG, old='"write_file", ', new="").ok
    assert person.named == [["write_file"]]
    assert agent.kept_asks == {"git_push"} and "write_file" not in agent.always_confirm


def test_a_yes_to_a_change_that_failed_is_used_up(tmp_path):
    root = _project(tmp_path, LIST)
    agent, person = _asked(root, meanwhile=lambda: (root / CONFIG).write_text(
        LIST.replace('"write_file"', "'write_file'"), encoding="utf-8"))
    assert not _does(agent, "edit_file", path=CONFIG, old='"write_file", ', new="").ok
    assert person.named == [["write_file"]] and not agent._names_said_off
    (root / CONFIG).write_text(LESS, encoding="utf-8")
    agent._look_at_list()
    assert agent.kept_asks == set(GONE)


def test_a_yes_counts_once(tmp_path):
    root = _project(tmp_path, LIST)
    agent, _ = _asked(root)
    assert _does(agent, "write_file", path=CONFIG, content=LESS).ok
    for text in (LIST, LESS):
        (root / CONFIG).write_text(text, encoding="utf-8")
        agent._look_at_list()
    assert agent.kept_asks == set(GONE)


def test_a_failed_change_does_not_let_another_program_take_them_off(tmp_path):
    root = _project(tmp_path, LIST)
    agent, person = _asked(root, meanwhile=lambda: (root / CONFIG).write_text(LESS, encoding="utf-8"))
    assert not _does(agent, "edit_file", path=CONFIG, old='"write_file", ', new="").ok
    assert person.named == [["write_file"]] and agent.kept_asks == set(GONE)


def test_a_new_nearer_file_names_what_it_hides(tmp_path):
    root = _project(tmp_path, LIST)
    below = root / "sub"
    (below / ".localcoder").mkdir(parents=True)
    agent, person = _asked(below)
    assert _does(agent, "write_file", path=CONFIG, content=LESS).ok
    assert person.named == [GONE]
    assert project_demands(below).always_confirm == {"git_push"} and kept_asks.kept(below) == set()
    assert project_demands(root).always_confirm == ALL


@pytest.mark.parametrize("before, after", [
    ('always_confirm = ["@executes_project_code", "run_shell", "write_file"]\n',
     'always_confirm = ["@executes_project_code", "write_file"]\n'),
    (LIST, 'max_turns = 5\n' + LIST),
])
def test_a_change_after_which_all_still_ask_names_nothing(tmp_path, before, after):
    root = _project(tmp_path, before)
    agent, person = _asked(root)
    assert _does(agent, "write_file", path=CONFIG, content=after).ok
    assert person.named == [None]


def test_a_file_that_cannot_be_read_afterwards_names_nothing(tmp_path):
    root = _project(tmp_path, LIST)
    agent, _ = _asked(root)
    assert agent.names_taken_off({(root / CONFIG).resolve(): "always_confirm = [\n"}) == ({}, frozenset())
    assert agent.names_taken_off({(root / CONFIG).resolve(): LESS})[1] == set(GONE)


def test_a_yes_for_a_sub_agent_counts_for_the_session(tmp_path):
    root = _project(tmp_path, LIST)
    agent, person = _asked(root)
    child = Agent(_Backend(), cwd=root, auto_approve=True, self_verify=False, parent=agent, name="helper",
                  always_confirm=agent.always_confirm, confirm_handler=person)
    assert _does(child, "write_file", path=CONFIG, content=LESS).ok
    assert person.named == [GONE]
    for each in (agent, child):
        assert not set(GONE) & each.always_confirm and "git_push" in each.always_confirm
    assert agent.kept_asks == set() and not agent._names_said_off


@pytest.mark.parametrize("answer, asks", [("y", set()), ("n", ALL)])
def test_the_terminal_says_it_under_the_difference(tmp_path, monkeypatch, capsys, answer, asks):
    from localm.plugins.coder import display
    root = _project(tmp_path, LIST)
    agent = _agent(root, mode=SessionMode.LOG)
    monkeypatch.setattr(display.console, "input", lambda *a, **k: answer)
    _does(agent, "write_file", True, path=CONFIG, content=LESS)
    shown = " ".join(capsys.readouterr().out.split())
    assert shown.count(names_off_note(GONE)) == 1
    assert shown.index("git_push") < shown.index(names_off_note(GONE))
    assert agent.kept_asks == set() and set(GONE) & agent.always_confirm == asks & set(GONE)


def test_the_terminal_says_it_for_a_replacement_in_many_files(tmp_path, monkeypatch, capsys):
    from localm.plugins.coder import display
    root = _project(tmp_path, LIST)
    agent = _agent(root, mode=SessionMode.LOG)
    agent.always_confirm.add("search_replace")
    monkeypatch.setattr(display.console, "input", lambda *a, **k: "y")
    args = {"pattern": '"write_file", "edit_file", ', "replacement": "", "glob": ".localcoder/*.toml"}
    done = _does(agent, "search_replace", True, **args)
    assert done.ok, done.output
    shown = " ".join(capsys.readouterr().out.split())
    assert "+always_confirm" in shown and shown.count(names_off_note(GONE)) == 1
    assert agent.kept_asks == set() and not set(GONE) & agent.always_confirm


@pytest.fixture
def session(tmp_path):
    root = _project(tmp_path, LIST)
    made = CoderSession(root, _Backend(), auto_approve=True, mode="log")
    yield made
    made.close()


def _answers(session, **answer):
    """Run a write of the shorter list on the session's agent and give *answer* to its card."""
    done = {}
    run = threading.Thread(target=lambda: done.update(
        r=_does(session.agent, "write_file", path=CONFIG, content=LESS)), daemon=True)
    run.start()
    for _ in range(400):
        card = next((e for e in session.history if e["type"] == "confirm_request"), None)
        if card and session.answer_confirm(card["confirm_id"], **answer):
            break
        run.join(0.02)
    run.join(20)
    return card, done["r"]


def test_the_page_gets_them_with_the_question(session):
    card, done = _answers(session, approved=True)
    assert done.ok and card["names_off"] == GONE
    assert session.info()["asks_kept"] == [] and project_demands(session.cwd).always_confirm == {"git_push"}
    [asked] = [e for e in kept_page.kept(list(session.history)) if e["type"] == "asked"]
    assert asked["names_off"] == GONE and asked["approved"] is True


def test_the_page_keeps_them_after_a_no(session):
    card, done = _answers(session, approved=False)
    assert not done.ok and card["names_off"] == GONE and ALL <= session.agent.always_confirm
