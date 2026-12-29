"""The session record names every file of the project that changed while a command ran,
under its own name, and no other."""

from __future__ import annotations

import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from localm.plugins.coder.parser import ToolCall
from tests.plugins.coder.test_loose_call_format import _agent, _Backend

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


def _git(folder, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=folder, check=True, capture_output=True)


@pytest.fixture(params=["", "app"], ids=["root", "below the root"])
def project(tmp_path, request):
    """A project with committed files, at the root of its repository or in a folder of it."""
    top = tmp_path / "repo"
    folder = top / request.param
    folder.mkdir(parents=True)
    for name in ("notes.txt", "a.txt", "gr\u00fc\u00df e.txt"):
        (folder / name).write_text("one\n", encoding="utf-8")
    _git(top, "init", "-q")
    _git(top, "add", "-A")
    _git(top, "commit", "-qm", "s")
    return folder


def _call(agent, name, **args):
    result = agent._execute_tool(ToolCall(name=name, args=args, raw="", start=0, end=0), interactive=False)
    assert result.ok, result.output


def _command(agent, code):
    """Run *code* with Python as a shell command of the session."""
    script = agent.cwd.parent / "command_of_the_test.py"
    script.write_text(code, encoding="utf-8")
    _call(agent, "run_shell", command=f'"{sys.executable}" "{script}"')


def _write(name, text="two"):
    return f"open({name!r}, 'a', encoding='utf-8').write({text!r})\n"


def _said(agent):
    return agent._grounding_footer().strip()


def test_a_file_that_had_edits_before_is_named(project):
    (project / "notes.txt").write_text("edited before\n", encoding="utf-8")
    agent = _agent(project, _Backend([]))
    _command(agent, _write("notes.txt"))
    assert _said(agent) == "[session record: 1 file(s) changed while commands ran: notes.txt]"


def test_a_file_in_a_folder_git_does_not_know_is_named_itself(project):
    (project / "gen").mkdir()
    (project / "gen/x.txt").write_text("x", encoding="utf-8")
    agent = _agent(project, _Backend([]))
    _command(agent, _write("gen/x.txt"))
    assert _said(agent) == "[session record: 1 file(s) changed while commands ran: gen/x.txt]"


def test_a_name_with_other_letters_is_written_as_it_is(project):
    agent = _agent(project, _Backend([]))
    _command(agent, _write("gr\u00fc\u00df e.txt"))
    assert _said(agent) == "[session record: 1 file(s) changed while commands ran: gr\u00fc\u00df e.txt]"


@pytest.mark.parametrize("name", ["a.txt", "gr\u00fc\u00df e.txt"])
@pytest.mark.parametrize("command_first", [True, False])
def test_a_file_changed_both_ways_is_named_once(project, name, command_first):
    agent = _agent(project, _Backend([]))
    steps = [lambda: _command(agent, _write(name)), lambda: _call(agent, "edit_file", path=name, old="one", new="1")]
    for step in steps if command_first else reversed(steps):
        step()
    assert _said(agent) == f"[session record: 1 file(s) changed: {name}]"


def test_a_removed_file_is_named_and_one_put_back_is_not(project):
    agent = _agent(project, _Backend([]))
    _command(agent, "import os\nos.remove('notes.txt')\n" + _write("a.txt"))
    _command(agent, "open('a.txt', 'w', encoding='utf-8', newline='').write(open('a.txt', encoding='utf-8', newline='').read().replace('two', ''))\n")
    assert _said(agent) == "[session record: 1 file(s) changed while commands ran: notes.txt]"


def test_what_changed_between_two_commands_is_not_theirs(project):
    agent = _agent(project, _Backend([]))
    _command(agent, _write("a.txt"))
    (project / "notes.txt").write_text("by the person\n", encoding="utf-8")
    _command(agent, "print('nothing')\n")
    assert _said(agent) == "[session record: 1 file(s) changed while commands ran: a.txt]"


def test_a_change_while_a_job_runs_is_named(project):
    agent = _agent(project, _Backend([]))
    _command(agent, "print('nothing')\n")
    with patch.object(agent, "_has_shell_jobs", return_value=True):
        (project / "notes.txt").write_text("by the job\n", encoding="utf-8")
        assert "1 file(s) changed while commands ran: notes.txt" in _said(agent)


def test_files_of_a_check_and_caches_are_left_out(project):
    agent = _agent(project, _Backend([]))
    _command(agent, "import os\nos.mkdir('__pycache__')\n" + _write("__pycache__/m.pyc") + _write("a.txt") + _write("notes.txt"))
    agent._changed_by_checks.append(("ruff", False, ("a.txt",)))
    assert "1 file(s) changed while commands ran: notes.txt" in _said(agent)


def test_a_new_session_starts_with_nothing(project):
    agent = _agent(project, _Backend([]))
    _command(agent, _write("a.txt"))
    agent.reset()
    assert _said(agent) == "[session record: no files changed]"


def test_the_names_of_git_are_those_of_the_project(project):
    (project.parent / "outside.txt").write_text("x", encoding="utf-8")
    _git(project, "mv", "a.txt", "b -> c.txt" if sys.platform != "win32" else "b c.txt")
    (project / "gr\u00fc\u00df e.txt").write_text("two\n", encoding="utf-8")
    names = set(_agent(project, _Backend([]))._git_status_map())
    assert {"b -> c.txt" if sys.platform != "win32" else "b c.txt", "gr\u00fc\u00df e.txt"} == names - {"../outside.txt"}
