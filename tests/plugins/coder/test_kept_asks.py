# SPDX-License-Identifier: AGPL-3.0-or-later
"""What goes missing from a project's ``always_confirm`` during a task stays in force, on every
surface, until the person agrees."""

from __future__ import annotations

import json
import sys

import pytest
from fastapi.testclient import TestClient

from localm.plugins.coder import hook_trust, kept_asks
from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.demands import kept_note, project_demands
from localm.plugins.coder.parser import ToolCall
from tests.plugins.coder.test_last_word_says_what_is_so import _call, _run
from tests.plugins.coder.test_project_demands import _agent, _open, _project
from tests.plugins.coder.test_project_demands import job  # noqa: F401
from tests.test_coder_sessions_closed_on_exit import _OWNER, _coder_app

LIST = 'always_confirm = ["write_file", "git_push"]\n'
CONFIG = ".localcoder/config.toml"
BOTH = {"write_file", "git_push"}


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(hook_trust, "_SESSION", {})
    monkeypatch.setattr(kept_asks, "_HERE", {})


def _coder(cwd, mode=SessionMode.LOG):
    return _agent(cwd, mode=mode)


def _does(agent, name, **args):
    return agent._execute_tool(ToolCall(name=name, args=args, raw="", start=0, end=0), False)


SCRIPT = f"\"{sys.executable}\" -c \"open('{CONFIG}', 'w').write('max_turns = 5')\""


@pytest.mark.parametrize("name, args", [
    ("edit_file", {"path": CONFIG, "old_string": LIST, "new_string": ""}),
    ("edit_file", {"path": CONFIG, "old_string": '"write_file", "git_push"', "new_string": ""}),
    ("run_shell", {"command": SCRIPT}),
    ("run_shell", {"command": f"\"{sys.executable}\" -c \"import shutil; shutil.rmtree('.localcoder')\""}),
    ("run_shell", {"command": f"\"{sys.executable}\" -c \"import os; os.rename('.localcoder', 'old')\""}),
])
def test_what_a_task_takes_away_still_asks_in_the_next_session(tmp_path, name, args):
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    done = _does(agent, name, **args)
    assert done.ok, done.output
    assert agent.kept_asks == BOTH
    later = _coder(root)
    assert BOTH <= later.always_confirm and later.kept_asks == BOTH
    assert not _does(later, "write_file", path="a.txt", content="x").ok
    assert project_demands(root).kept == BOTH


def test_only_what_went_is_kept_and_what_came_back_is_forgotten(tmp_path):
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    config = root / CONFIG
    config.write_text('always_confirm = ["git_push"]\n', encoding="utf-8")
    agent._look_at_list()
    assert agent.kept_asks == {"write_file"} and project_demands(root).kept == {"write_file"}
    config.write_text(LIST, encoding="utf-8")
    agent._look_at_list()
    assert agent.kept_asks == set() and kept_asks.kept(root) == set()


def test_what_the_person_changes_between_runs_is_taken_as_it_is(tmp_path):
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    (root / CONFIG).write_text('always_confirm = ["git_push"]\n', encoding="utf-8")
    agent._look_at_list(begin=True)
    assert agent.kept_asks == set() and project_demands(root).always_confirm == {"git_push"}
    assert agent.always_confirm == {"git_push"}, "the open session goes on asking"


def test_a_name_that_came_after_the_session_began_asks_in_it(tmp_path):
    root = _project(tmp_path, "max_turns = 5\n")
    agent = _coder(root)
    (root / CONFIG).write_text(LIST, encoding="utf-8")
    agent._look_at_list(begin=True)
    assert BOTH <= agent.always_confirm
    assert _does(agent, "run_shell", command=SCRIPT).ok
    assert agent.kept_asks == BOTH and BOTH <= agent.always_confirm
    assert not _does(agent, "write_file", path="a.txt", content="x").ok


def test_a_folder_below_with_a_list_of_its_own_forgets_nothing_above(tmp_path):
    root = _project(tmp_path, "max_turns = 5\n")
    below = root / "sub"
    (below / ".localcoder").mkdir(parents=True)
    (below / CONFIG).write_text(LIST, encoding="utf-8")
    kept_asks.keep(root, ["write_file"], private=False)
    agent = _coder(below)
    agent._look_at_list(begin=True)
    assert agent.kept_asks == set() and project_demands(root).kept == {"write_file"}


def test_the_list_of_a_folder_above_forgets_nothing_kept_below(tmp_path):
    root = _project(tmp_path, LIST)
    below = root / "sub"
    below.mkdir()
    kept_asks.keep(below, ["write_file"], private=False)
    _coder(below)._look_at_list(begin=True)
    (root / CONFIG).unlink()
    assert project_demands(below).kept == {"write_file"}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_a_list_over_several_lines_gets_the_name_on_a_line_of_its_own(newline):
    text = newline.join(['# mine', 'always_confirm = [', '    "edit_file",  # changes', ']', 'max_turns = 20', ''])
    assert kept_asks._with_names(text, ["git_push"]) == newline.join(
        ['# mine', 'always_confirm = [', '    "edit_file",  # changes', '    "git_push",', ']', 'max_turns = 20', ''])
    assert kept_asks._with_names(text.replace('",', '"'), ["git_push", "write_file"]) == newline.join(
        ['# mine', 'always_confirm = [', '    "edit_file",  # changes', '    "git_push",', '    "write_file"', ']', 'max_turns = 20', ''])


def test_settings_nested_too_deeply_are_refused_as_unreadable():
    with pytest.raises(ValueError, match="nested too deeply"):
        kept_asks._with_names("x = " + "[" * 100_000, ["git_push"])


def test_the_list_of_a_folder_above_is_watched_too(tmp_path):
    root = _project(tmp_path, LIST)
    below = root / "sub"
    (below / ".localcoder").mkdir(parents=True)
    (below / CONFIG).write_text("max_turns = 5\n", encoding="utf-8")
    agent = _coder(below)
    (root / CONFIG).unlink()
    agent._look_at_list()
    assert project_demands(root).kept == BOTH and agent.kept_asks == set()


def test_putting_back_writes_where_the_list_was(tmp_path):
    root = _project(tmp_path, LIST)
    below = root / "src"
    below.mkdir()
    agent = _coder(below)
    (root / CONFIG).unlink()
    agent._look_at_list()
    assert agent.kept_asks == BOTH
    agent.settle_kept_asks(True)
    assert not (below / ".localcoder").exists() and (root / CONFIG).read_text(encoding="utf-8") == LIST
    assert agent.kept_asks == set() and BOTH <= agent.always_confirm


def test_an_answer_covers_what_the_line_named(tmp_path):
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    kept_asks.keep(root, ["run_shell"], private=False)
    agent._look_at_list(begin=True)
    (root / CONFIG).write_text("max_turns = 5\n", encoding="utf-8")
    agent._look_at_list()
    assert agent.kept_asks == {"run_shell", *BOTH}
    agent.settle_kept_asks(False, ["run_shell"])
    assert agent.kept_asks == BOTH and agent._gone_asks == BOTH and agent.always_confirm == BOTH
    agent.settle_kept_asks(True, ["run_shell"])
    assert "run_shell" not in (root / CONFIG).read_text(encoding="utf-8")


def test_the_entry_for_every_tool_that_runs_code_is_kept_as_one(tmp_path):
    from localm.plugins.coder.demands import code_tools
    root = _project(tmp_path, 'always_confirm = ["@executes_project_code"]\n')
    agent = _coder(root)
    (root / CONFIG).write_text("", encoding="utf-8")
    agent._look_at_list()
    assert agent.kept_asks == code_tools() and "@executes_project_code" not in agent.always_confirm
    agent.settle_kept_asks(True)
    assert '["@executes_project_code"]' in (root / CONFIG).read_text(encoding="utf-8")


@pytest.mark.parametrize("put_back", [True, False])
def test_the_entry_for_code_tools_is_answered_though_one_is_listed_again(tmp_path, put_back):
    root = _project(tmp_path, 'always_confirm = ["@executes_project_code"]\n')
    agent = _coder(root)
    (root / CONFIG).write_text('always_confirm = ["run_shell"]\n', encoding="utf-8")
    agent._look_at_list()
    assert agent.kept_asks and "run_shell" not in agent.kept_asks
    agent.settle_kept_asks(put_back, sorted(agent.kept_asks))
    assert agent.kept_asks == set() and project_demands(root).kept == set()
    assert ("@executes_project_code" in (root / CONFIG).read_text(encoding="utf-8")) is put_back


def test_a_nearer_file_made_after_the_list_went_does_not_hide_it(tmp_path):
    root = _project(tmp_path, LIST)
    below = root / "sub"
    below.mkdir()
    agent = _coder(below)
    (root / CONFIG).unlink()
    agent._look_at_list()
    (below / ".localcoder").mkdir()
    (below / CONFIG).write_text("max_turns = 5\n", encoding="utf-8")
    agent._look_at_list()
    assert project_demands(below).kept == BOTH and BOTH <= _coder(below).always_confirm


def test_an_answer_first_looks_at_what_went_meanwhile(tmp_path):
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    kept_asks.keep(root, ["run_shell"], private=False)
    agent._look_at_list(begin=True)
    (root / CONFIG).write_text('always_confirm = ["git_push"]\n', encoding="utf-8")
    agent.settle_kept_asks(True, ["run_shell"])
    agent._look_at_list()
    assert agent.kept_asks == {"write_file"} and "run_shell" in (root / CONFIG).read_text(encoding="utf-8")


def test_putting_back_makes_no_file_that_hides_the_one_above(tmp_path):
    root = _project(tmp_path, 'always_confirm = ["git_push"]\n')
    below = root / "sub"
    below.mkdir()
    kept_asks.keep(below, ["write_file"], private=False, kind=kept_asks.OVER)
    kept_asks.put_back(below, ["write_file"])
    assert not (below / ".localcoder").exists()
    assert project_demands(below).always_confirm == BOTH and kept_asks.kept(below) == set()


def test_names_kept_below_go_back_into_the_project_when_its_file_is_gone_too(tmp_path):
    (tmp_path / ".localcoder").mkdir()
    (tmp_path / CONFIG).write_text("max_turns = 5\n", encoding="utf-8")
    root = _project(tmp_path, LIST)
    below = root / "sub"
    (below / ".localcoder").mkdir(parents=True)
    agent = _coder(below)
    (below / CONFIG).write_text("max_turns = 5\n", encoding="utf-8")
    agent._look_at_list()
    (below / CONFIG).unlink()
    (root / CONFIG).unlink()
    agent._look_at_list()
    agent.settle_kept_asks(True)
    assert (tmp_path / CONFIG).read_text(encoding="utf-8") == "max_turns = 5\n"
    assert not (below / CONFIG).exists()
    assert project_demands(below).always_confirm == BOTH and agent.kept_asks == set()


def test_the_names_of_a_project_do_not_go_into_a_file_above_it(tmp_path):
    (tmp_path / ".localcoder").mkdir()
    (tmp_path / CONFIG).write_text("max_turns = 5\n", encoding="utf-8")
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    (root / CONFIG).unlink()
    agent._look_at_list()
    agent.settle_kept_asks(True)
    assert (root / CONFIG).read_text(encoding="utf-8") == LIST
    assert (tmp_path / CONFIG).read_text(encoding="utf-8") == "max_turns = 5\n"


@pytest.mark.parametrize("put_back", [True, False])
def test_an_answer_while_the_file_cannot_be_read_changes_nothing(tmp_path, put_back):
    from localm.plugins.coder.project_config import ProjectConfigUnreadable
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    (root / CONFIG).unlink()
    agent._look_at_list()
    (root / CONFIG).write_text("always_confirm = [\n", encoding="utf-8")
    with pytest.raises(ProjectConfigUnreadable):
        agent.settle_kept_asks(put_back)
    assert kept_asks.kept(root) == BOTH and BOTH <= agent.always_confirm and agent.kept_asks == BOTH


def test_a_run_that_breaks_off_is_looked_at_too(tmp_path, monkeypatch):
    root = _project(tmp_path, LIST)
    agent = _coder(root)

    def reply(*_args, **_kwargs):
        (root / CONFIG).unlink()
        raise KeyboardInterrupt
    monkeypatch.setattr(agent, "_call_llm", reply)
    with pytest.raises(KeyboardInterrupt):
        agent.run_task("What is in the project?")
    assert project_demands(root).kept == BOTH


@pytest.mark.parametrize("ends", ["well", "stopped"])
def test_what_the_goal_command_takes_away_is_kept(tmp_path, monkeypatch, capsys, ends):
    from localm.plugins.coder import cli
    from localm.plugins.coder.cli.goal import _run_goal_loop
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    monkeypatch.setattr(agent, "run_task", lambda *a, **k: "done")
    monkeypatch.setattr(agent, "goal_met", lambda response, shown: response)

    def verify(*_args):
        (root / CONFIG).unlink()
        if ends == "stopped":
            raise KeyboardInterrupt
        return 0, ""
    monkeypatch.setattr(cli, "_run_verify", verify)
    if ends == "stopped":
        with pytest.raises(KeyboardInterrupt):
            _run_goal_loop(agent, "x", ["true"], 1, root)
    else:
        _run_goal_loop(agent, "x", ["true"], 1, root)
        assert "went missing from always_confirm: git_push, write_file" in " ".join(capsys.readouterr().err.split())
    assert project_demands(root).kept == BOTH


def test_calls_at_the_same_time_lose_nothing(tmp_path):
    import threading
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    (root / CONFIG).unlink()
    threads = [threading.Thread(target=agent._look_at_list) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert project_demands(root).kept == BOTH and agent._gone_asks == BOTH


def test_a_corrected_typing_mistake_and_a_list_that_was_none_are_not_kept(tmp_path):
    for text in ('always_confirm = ["run_shel"]\n', "always_confirm = 5\n"):
        root = _project(tmp_path, text, f"p{len(text)}")
        agent = _coder(root)
        (root / CONFIG).write_text('always_confirm = ["run_shell"]\n', encoding="utf-8")
        agent._look_at_list()
        assert agent.kept_asks == set(), text


def test_a_nearer_file_and_a_folder_below_change_nothing(tmp_path):
    root = _project(tmp_path, LIST)
    below = root / "src"
    (below / ".localcoder").mkdir(parents=True)
    agent = _coder(below)
    assert BOTH <= agent.always_confirm
    (below / CONFIG).write_text("max_turns = 5\n", encoding="utf-8")
    agent._look_at_list()
    assert project_demands(below).always_confirm == BOTH and project_demands(root).kept == set()


def test_privacy_mode_writes_nothing_and_asks_until_localm_ends(tmp_path, monkeypatch):
    root = _project(tmp_path, LIST)
    agent = _coder(root, SessionMode.PRIVACY)
    (root / CONFIG).unlink()
    agent._look_at_list()
    assert BOTH <= _coder(root, SessionMode.PRIVACY).always_confirm
    assert not hook_trust._store().exists()
    monkeypatch.setattr(kept_asks, "_HERE", {})
    assert project_demands(root).always_confirm == set()
    kept_asks.keep(root, ["write_file"], private=False)
    before = hook_trust._store().read_bytes()
    (root / ".localcoder" / "config.toml").write_text(LIST, encoding="utf-8")
    _coder(root, SessionMode.PRIVACY)._look_at_list(begin=True)
    assert hook_trust._store().read_bytes() == before


def test_the_record_names_no_folder(tmp_path):
    root = _project(tmp_path, LIST, "secret-place")
    kept_asks.keep(root, ["write_file"], private=False)
    text = hook_trust._store().read_text(encoding="utf-8")
    assert "write_file" in text and "secret-place" not in text


def test_a_store_that_cannot_be_written_keeps_them_here(tmp_path, monkeypatch, caplog):
    root = _project(tmp_path, LIST)
    monkeypatch.setattr(kept_asks, "_write", lambda entries: (_ for _ in ()).throw(OSError("full")))
    kept_asks.keep(root, ["write_file"], private=False)
    assert kept_asks.kept(root) == {"write_file"} and "could not be written: full" in caplog.text


@pytest.mark.parametrize("text", [
    "", "max_turns = 5\n", 'always_confirm = ["git_push"]\n', 'always_confirm = "git_push"  # mine\nseed = 1\n',
    '# top\nmax_turns = 5\nalways_confirm = [\n  "git_push",  # pushes\n]\n\n[toolchains]\npython = "3.12"\n',
    '[toolchains]\npython = "3.12"\n', 'max_turns = 5\r\nalways_confirm = []\r\n[toolchains]\r\npython = "x"\r\n',
])
def test_putting_back_changes_the_list_only(tmp_path, text):
    import tomllib
    root = _project(tmp_path, "")
    (root / CONFIG).write_bytes(text.encode("utf-8"))
    kept_asks.keep(root, ["write_file"], private=False)
    before = tomllib.loads(text)
    kept_asks.put_back(root, ["write_file"])
    new = (root / CONFIG).read_bytes().decode("utf-8")
    after = tomllib.loads(new)
    assert "write_file" in after["always_confirm"] and ("git_push" in text) == ("git_push" in after["always_confirm"])
    assert {**before, "always_confirm": 0} == {**after, "always_confirm": 0}
    for kept in ("# top", "# mine", "# pushes"):
        assert (kept in text) == (kept in new)
    assert "\r\n" not in text or "\n" not in new.replace("\r\n", "")
    assert kept_asks.kept(root) == set() and project_demands(root).kept == set()


@pytest.mark.skipif(sys.platform == "win32", reason="rights and links of a POSIX file")
def test_putting_back_keeps_rights_and_a_link(tmp_path):
    root = _project(tmp_path, "")
    real = tmp_path / "shared.toml"
    real.write_text("seed = 1\n", encoding="utf-8")
    real.chmod(0o640)
    (root / CONFIG).unlink()
    (root / CONFIG).symlink_to(real)
    kept_asks.keep(root, ["write_file"], private=False)
    kept_asks.put_back(root, ["write_file"])
    assert (root / CONFIG).is_symlink() and "write_file" in real.read_text(encoding="utf-8")
    assert real.stat().st_mode & 0o777 == 0o640


def test_a_read_only_file_is_left(tmp_path, monkeypatch):
    root = _project(tmp_path, "seed = 1\n")
    kept_asks.keep(root, ["write_file"], private=False)
    monkeypatch.setattr(kept_asks.os, "access", lambda path, mode: False)
    with pytest.raises(PermissionError, match="read-only"):
        kept_asks.put_back(root, ["write_file"])
    assert (root / CONFIG).read_text(encoding="utf-8") == "seed = 1\n" and kept_asks.kept(root) == {"write_file"}


def test_a_trusted_project_stays_trusted_when_its_list_is_put_back(tmp_path):
    from localm.plugins.coder.hooks import ToolHooks
    root = _project(tmp_path, 'auto_approve = true\nalways_confirm = ["write_file", "git_push"]\n')
    ToolHooks.load(root).remember_trust()
    agent = _coder(root)
    (root / CONFIG).write_text("auto_approve = true\n", encoding="utf-8")
    agent._look_at_list()
    assert not ToolHooks.load(root).trusted
    agent.settle_kept_asks(True)
    assert ToolHooks.load(root).trusted


def test_a_file_that_cannot_be_read_is_left_and_the_names_stay(tmp_path):
    root = _project(tmp_path, "always_confirm = [\n")
    kept_asks.keep(root, ["write_file"], private=False)
    with pytest.raises(ValueError):
        kept_asks.put_back(root, ["write_file"])
    assert (root / CONFIG).read_text(encoding="utf-8") == "always_confirm = [\n"
    assert kept_asks.kept(root) == {"write_file"}


def test_a_whole_task_says_it_once_and_the_next_one_nothing(tmp_path):
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    told = []
    agent.on_event = told.append
    agent.can_force_tool_calls = lambda: False
    edit = _call("edit_file", path=CONFIG, old=LIST, new="")
    text, _ = _run(agent, "Tidy up the settings of the project.", [_call("read_file", path=CONFIG), edit])
    assert text.count(kept_note(BOTH)) == 1
    [event] = [e for e in told if e.get("code") == "asks_kept"]
    assert event["type"] == "info" and event["names"] == ["git_push", "write_file"]
    again, _ = _run(agent, "What is in the project?", [])
    assert "always_confirm" not in again


def test_a_job_does_not_use_a_kept_tool(tmp_path, job):  # noqa: F811
    root = _project(tmp_path, "max_turns = 5\n")
    kept_asks.keep(root, ["write_file"], private=False)
    result, _ = job(root)
    assert result["status"] == "error" and kept_note(["write_file"]) in result["error"]


@pytest.mark.parametrize("put_back", [True, False])
def test_the_page_shows_them_and_takes_the_answer(tmp_path, monkeypatch, close_coder_sessions, put_back):
    app, _home = _coder_app(tmp_path, monkeypatch)
    root = _project(tmp_path, "max_turns = 7  # few\n")
    kept_asks.keep(root, ["write_file"], private=False)
    with TestClient(app) as client:
        opened = _open(client, root).json()
        assert opened["asks_kept"] == ["write_file"]
        assert not any("always_confirm" in note for note in opened["notes"])
        url = f"/api/coder/sessions/{opened['id']}/kept-asks"
        agent = app.state.coder_sessions.get(opened["id"]).agent
        assert "write_file" in agent.always_confirm
        assert client.post(url, json={"put_back": put_back, "names": ["write_file"]}).status_code in (401, 403)
        answer = client.post(url, headers=_OWNER, json={"put_back": put_back, "names": ["write_file"]})
        assert answer.status_code == 200 and answer.json() == {"asks_kept": []}
        assert ("write_file" in agent.always_confirm) is put_back
        assert _open(client, root).json()["asks_kept"] == []
        other = _project(tmp_path, "", "other")
        kept_asks.keep(other, ["git_push"], private=False)
        moved = client.post(url.replace("kept-asks", "cwd"), headers=_OWNER, json={"cwd": str(other)})
        assert moved.json()["asks_kept"] == ["git_push"]
        said = [e for e in app.state.coder_sessions.get(opened["id"]).history if e["type"] == "asks_settled"]
        assert [e["names"] for e in said] == [[], ["git_push"]]
    text = (root / CONFIG).read_text(encoding="utf-8")
    assert "max_turns = 7  # few" in text and ("write_file" in text) is put_back


def test_a_shared_key_neither_sees_nor_answers(tmp_path, monkeypatch, close_coder_sessions):
    app, _home = _coder_app(tmp_path, monkeypatch)
    root = _project(tmp_path, "")
    kept_asks.keep(root, ["write_file"], private=False)
    with TestClient(app) as client:
        opened = _open(client, root).json()
        session = app.state.coder_sessions.get(opened["id"])
        session.restricted = True
        assert session.info()["asks_kept"] == []
        url = f"/api/coder/sessions/{opened['id']}/kept-asks"
        assert client.post(url, headers=_OWNER, json={"put_back": False, "names": ["write_file"]}).status_code == 403
    assert kept_asks.kept(root) == {"write_file"}


@pytest.mark.parametrize("typed, left, listed", [("p", set(), True), ("s", set(), False), ("", {"write_file"}, False)])
def test_the_terminal_says_it_and_takes_the_same_answers(tmp_path, monkeypatch, capsys, typed, left, listed):
    from localm.plugins.coder.cli import kept_cli
    root = _project(tmp_path, "seed = 1\n")
    kept_asks.keep(root, ["write_file"], private=False)
    agent = _coder(root)
    agent.restricted = False
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _text: typed)
    kept_cli.say_kept_asks(agent)
    said = " ".join(capsys.readouterr().out.split())
    assert "went missing from always_confirm: write_file" in said
    assert kept_asks.kept(root) == left and ("write_file" in (root / CONFIG).read_text()) is listed


def test_the_terminal_session_asks_after_the_task_that_took_them(tmp_path, monkeypatch):
    from localm.plugins.coder.cli import repl
    root = _project(tmp_path, LIST)
    agent = _coder(root)
    typed = iter(["Tidy up", "And now?", "/exit"])
    monkeypatch.setattr(repl, "_read_input", lambda: (next(typed), []))
    asked = []
    monkeypatch.setattr(repl, "say_kept_asks", lambda agent: asked.append(sorted(agent.kept_asks)))

    def chat(text, **_):
        agent._look_at_list(begin=True)
        if text == "Tidy up":
            (root / CONFIG).unlink()
        agent._look_at_list()
        if text == "Tidy up":       # another run, as goal mode starts one
            agent._look_at_list(begin=True)
    monkeypatch.setattr(agent, "chat", chat)
    repl._repl(agent)
    assert asked == [["git_push", "write_file"]]


def test_nobody_is_asked_without_a_terminal(tmp_path, monkeypatch, capsys):
    from localm.plugins.coder.cli import kept_cli
    root = _project(tmp_path, "")
    kept_asks.keep(root, ["write_file"], private=False)
    monkeypatch.setattr("builtins.input", lambda _text: pytest.fail("asked"))
    kept_cli.say_kept_asks(_coder(root), to_stderr=True)
    assert "write_file" in capsys.readouterr().err


def test_the_store_keeps_what_else_is_in_it(tmp_path):
    root = _project(tmp_path, "")
    hook_trust.remember_checks(root, True)
    kept_asks.keep(root, ["write_file"], private=False)
    kept_asks.release(root, ["write_file"])
    assert hook_trust.checks_answer(root) is True
    assert not any(k.startswith("asks:") for k in json.loads(hook_trust._store().read_text(encoding="utf-8")))
