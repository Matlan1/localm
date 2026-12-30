"""The session record names every file of the project that changed while a command ran,
under its own name, and no other."""

from __future__ import annotations

import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.plugins.coder import leftovers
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
    script = agent.cwd.parent / "do_it.py"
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
    _command(agent, "text = open('a.txt', encoding='utf-8', newline='').read()\nopen('a.txt', 'w', encoding='utf-8', newline='').write(text.replace('two', ''))\n")
    assert _said(agent) == "[session record: 1 file(s) changed while commands ran: notes.txt]"


def test_what_changed_between_two_commands_is_not_theirs(project):
    agent = _agent(project, _Backend([]))
    _command(agent, _write("a.txt"))
    leftovers.settle()
    (project / "notes.txt").write_text("by the person\n", encoding="utf-8")
    _command(agent, "print('nothing')\n")
    assert "1 file(s) changed while commands ran: a.txt" in _said(agent)


def test_what_a_test_run_wrote_after_a_command_is_named(project):
    (project / "test_w.py").write_text("def test_w():\n    open('a.txt', 'a').write('two')\n", encoding="utf-8")
    agent = _agent(project, _Backend([]))
    _command(agent, "print('nothing')\n")
    leftovers.settle()
    with patch.object(leftovers, "pending", return_value=False):
        _call(agent, "run_tests")
        assert "1 file(s) changed while commands ran: a.txt" in _said(agent)


def _jobs(agent, *jobs):
    """While entered, *jobs* are the shell jobs of the run of *agent*."""
    return patch.multiple("localm.plugins.coder.jobs_run", run_jobs=lambda _: (list(jobs), None)), patch.object(agent, "_has_shell_jobs", return_value=True)


@pytest.mark.parametrize("ended", [{"state": "done", "left": 0}, {"state": "done", "left": 2}, {"state": "running", "left": 0}])
def test_a_job_counts_until_a_look_saw_its_end(project, ended):
    agent = _agent(project, _Backend([]))
    _command(agent, "print('nothing')\n")
    leftovers.settle()
    going, over = {"id": "j", **ended}, {"id": "j", "state": "done", "left": 0}
    for job, name, counts in ((going, "a.txt", True), (over, "notes.txt", ended != {"state": "done", "left": 0}), (over, "gr\u00fc\u00df e.txt", False)):
        jobs, has = _jobs(agent, job)
        with jobs, has:
            (project / name).write_text("changed\n", encoding="utf-8")
            assert (name in _said(agent)) is counts


def test_what_a_command_left_running_writes_before_it_is_found_is_named(project):
    agent = _agent(project, _Backend([]))
    _command(agent, "print('nothing')\n")
    with patch.object(leftovers, "pending", return_value=True):
        (project / "a.txt").write_text("late\n", encoding="utf-8")
        assert "1 file(s) changed while commands ran: a.txt" in _said(agent)


def test_a_job_whose_changes_are_named_is_not_called_unrecorded(project):
    agent = _agent(project, _Backend([]))
    _command(agent, "print('nothing')\n")
    agent._unrecorded = ["run_shell_background"]
    jobs, has = _jobs(agent, {"id": "j", "state": "running"})
    with jobs, has:
        (project / "a.txt").write_text("late\n", encoding="utf-8")
        assert "1 file(s) changed while commands ran: a.txt; 1 background job(s)" in _said(agent)
        agent._unrecorded = ["run_shell_background"] * 2
        (project / "notes.txt").write_text("late\n", encoding="utf-8")
        assert "2 command(s) ran whose file changes are not recorded" in _said(agent)


def test_caches_are_left_out_and_a_file_of_a_check_is_not(project):
    agent = _agent(project, _Backend([]))
    _command(agent, "import os\nos.mkdir('__pycache__')\n" + _write("__pycache__/m.pyc") + _write("a.txt"))
    agent._changed_by_checks.append(("ruff", False, ("a.txt",)))
    assert _said(agent) == "[session record: 1 file(s) changed while commands ran: a.txt]"


def test_a_change_that_no_look_shows_is_said_beside_the_names(project):
    (project / ".gitignore").write_text("ign.txt\n", encoding="utf-8")
    agent = _agent(project, _Backend([]))
    _command(agent, _write("a.txt"))
    _command(agent, _write("ign.txt"))
    assert _said(agent) == ("[session record: 1 file(s) changed while commands ran: a.txt; "
                            "1 command(s) ran whose file changes are not recorded]")


def test_a_look_that_fails_forgets_nothing(project):
    (project / "notes.txt").write_text("edited before\n", encoding="utf-8")
    agent = _agent(project, _Backend([]))
    _command(agent, _write("notes.txt"))
    with patch("localm.plugins.coder.predone_checks.Watch.look", return_value=None) as look:
        _command(agent, _write("a.txt"))
        _command(agent, "print('nothing')\n")
        said = _said(agent)
    assert "2 file(s) changed while commands ran: a.txt, notes.txt; 2 command(s) ran" in said
    assert look.call_count == 2


@pytest.mark.parametrize("entries", [[], ["run_shell_background"]])
def test_a_job_is_counted_once_when_a_look_fails(project, entries):
    agent = _agent(project, _Backend([]))
    agent._look_at_files()
    agent._unrecorded = list(entries)
    jobs, has = _jobs(agent, {"id": "j", "state": "running"})
    with jobs, has, patch("localm.plugins.coder.predone_checks.Watch.look", return_value=None):
        agent._look_at_files()
        agent._look_at_files()
    assert agent._unrecorded == ["run_shell_background"]


def test_a_command_of_another_run_is_not_waited_for(project):
    agent = _agent(project, _Backend([]))
    other = SimpleNamespace(owner="another run")
    with patch.object(leftovers, "_ended", [other]):
        assert leftovers.pending() and not leftovers.pending(agent.job_owner)
        other.owner = agent.job_owner
        assert leftovers.pending(agent.job_owner)
        agent._look_at_files()
        (project / "a.txt").write_text("by the person\n", encoding="utf-8")
        other.owner = "another run"
        assert not agent._look_at_files() and not agent._by_commands


def test_a_stop_ends_only_the_first_look(project):
    agent = _agent(project, _Backend([]))
    with patch.object(agent, "_cancel_check", return_value=True):
        assert not agent._look_at_files() and agent._files_seen is None
        agent._look_at_files(ran=True)
        (project / "a.txt").write_text("by the stopped command\n", encoding="utf-8")
        assert agent._look_at_files(ran=True)
    assert "1 file(s) changed while commands ran: a.txt" in _said(agent)


def test_a_file_of_the_folder_before_keeps_its_whole_name(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.txt").write_text("there already\n", encoding="utf-8")
    agent = _agent(project, _Backend([]))
    _command(agent, _write("notes.txt") + _write("a.txt"))
    _call(agent, "edit_file", path="a.txt", old="one", new="1")
    agent.set_cwd(other)
    assert f"1 file(s) changed while commands ran: {(project / 'notes.txt').as_posix()}" in _said(agent)
    _command(agent, _write("b.txt"))
    agent.set_cwd(project)
    said = _said(agent)
    assert "2 file(s) changed while commands ran: " in said and (other / "b.txt").as_posix() in said and "notes.txt" in said
    assert (project / "notes.txt").as_posix() not in said


def test_what_the_command_of_a_sub_agent_changed_is_named(project):
    agent, child = _agent(project, _Backend([])), _agent(project, _Backend([]))
    child.parent = agent
    _command(agent, "print('nothing')\n")
    _command(child, _write("a.txt"))
    child._unrecorded.append("run_shell")
    agent._absorb_child_state(child)
    leftovers.settle()
    assert "1 file(s) changed while commands ran: a.txt; 2 command(s) ran" in _said(agent)


def test_a_file_a_tool_made_and_a_command_removed_is_said_once(project):
    agent = _agent(project, _Backend([]))
    _call(agent, "write_file", path="w.txt", content="x\n")
    _command(agent, "import os\nos.remove('w.txt')\n")
    assert "changed while commands ran" not in _said(agent) and "created and deleted again: w.txt" in _said(agent)


def test_a_new_session_starts_with_nothing(project):
    agent = _agent(project, _Backend([]))
    _command(agent, _write("a.txt"))
    agent._unrecorded.append("run_shell")
    agent.reset()
    assert _said(agent) == "[session record: no files changed]"


def test_the_names_of_git_are_those_of_the_project(project):
    (project.parent / "outside.txt").write_text("x", encoding="utf-8")
    _git(project, "mv", "a.txt", "b -> c.txt" if sys.platform != "win32" else "b c.txt")
    (project / "gr\u00fc\u00df e.txt").write_text("two\n", encoding="utf-8")
    names = set(_agent(project, _Backend([]))._git_status_map())
    assert {"b -> c.txt" if sys.platform != "win32" else "b c.txt", "gr\u00fc\u00df e.txt"} == names - {"../outside.txt"}
