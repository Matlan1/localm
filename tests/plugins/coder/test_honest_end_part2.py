# SPDX-License-Identifier: AGPL-3.0-or-later
"""The end of a run, part 2: bullet summaries are checked for claims, a cut-off
call reaches the model before the self-verification nudge, a file the run
created and deleted again is not reviewed, the sensitive-files notice prints
once, the record names running background jobs and the REPL footer shows the
last test run."""

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from localm.plugins.coder.agent.loop import unmade_change_claim
from localm.plugins.coder.jobctl import LocalJobs

_PY = Path(sys.executable).as_posix()


def _make_agent(tmp_path: Path, **kwargs):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "test-model"
    backend.native_tools = False
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, **kwargs)


def _call(name: str, **args) -> str:
    return ("<tool_call>\n" + json.dumps({"name": name, "args": args})
            + "\n</tool_call>\n")


def _run(agent, task: str, replies: list[str]) -> str:
    it = iter(replies)
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
        return agent.run_task(task)


def _remove(name: str) -> str:
    return _call("run_shell", command=f'"{_PY}" -c "import os; os.remove(\'{name}\')"')


_FINDING_ANSWER = (
    "I have successfully implemented the DELETE /api/habits/<id>/logs route.\n"
    "1. **Added database function** in `database.py`\n"
    "2. **Added the route** in `server.py`\n"
    "3. **Added unit test** in `tests.py`:\n"
    "   - Added test cases to verify the functionality works correctly\n"
    "   - Tests cover attempting to clear logs for a non-existent habit (returns 404)\n")


def test_a_bullet_summary_naming_a_file_the_run_did_not_change_is_flagged():
    reason = unmade_change_claim(_FINDING_ANSWER, {"database.py", "server.py"})
    assert "tests.py" in reason and "database.py" not in reason


def test_a_bullet_summary_whose_files_were_changed_is_not_flagged():
    changed = {"database.py", "server.py", "tests.py"}
    assert unmade_change_claim(_FINDING_ANSWER, changed) == ""


@pytest.mark.parametrize("answer", [
    "- Will add tests to tests.py",
    "- Added test cases to verify the functionality",
    "- Should add a test to tests.py",
    "- Did not add tests.py",
])
def test_plans_and_bullets_without_a_file_are_not_flagged(answer):
    assert unmade_change_claim(answer, {"server.py"}) == ""


def test_a_bullet_without_a_file_is_not_a_claim_even_when_nothing_changed():
    assert unmade_change_claim("- Added test cases to verify the behaviour", set()) == ""
    assert unmade_change_claim("## Added in this release\n- Added a flag", set()) == ""


def test_a_first_person_claim_about_a_route_with_no_change_is_flagged():
    assert unmade_change_claim("I implemented the new route.", set()) != ""


def test_a_reply_cut_inside_a_call_reaches_the_model_before_the_verify_nudge(tmp_path):
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=True)
    cut = ('<tool_call>\n{"name": "edit_file", "args": {"path": "a.py", "old": "x = 1'
           '\\n\\n\\n')
    _run(agent, "write a.py then edit it", [
        _call("write_file", path="a.py", content="x = 1\n"),
        cut,
        "Done.",
        "Done after the check.",
        "Done.",
    ])
    users = [m["content"] for m in agent._messages if m["role"] == "user"]
    cut_at = next(i for i, u in enumerate(users) if "ended in the middle" in u)
    verify_at = [i for i, u in enumerate(users) if "[self-verification]" in u]
    assert all(i > cut_at for i in verify_at)


def test_a_file_created_and_deleted_again_is_not_in_the_record_or_the_review(tmp_path):
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "try a test", [
        _call("write_file", path="test_x.py", content="def test_a():\n    pass\n"),
        _remove("test_x.py"),
        "That scratch test is gone again."])
    assert "created and deleted again: test_x.py" in result
    assert "file(s) created" not in result
    assert "review these by hand" not in result
    assert "changed: test_x.py" not in result


def test_a_pre_existing_test_file_deleted_by_the_run_is_still_flagged(tmp_path):
    (tmp_path / "test_old.py").write_text("def test_a():\n    assert True\n",
                                          encoding="utf-8")
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "rewrite", [
        _call("read_file", path="test_old.py"),
        _call("write_file", path="test_old.py", content="def test_a():\n    pass\n"),
        _remove("test_old.py"),
        "Done."])
    assert "test_old.py" in result
    assert "created and deleted again" not in result
    assert "review these by hand" in result


def test_the_sensitive_files_notice_prints_once_on_a_one_shot(tmp_path):
    from localm.plugins.coder import display, runner
    (tmp_path / "test_keep.py").write_text("def test_a():\n    assert True\n",
                                           encoding="utf-8")
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    shown = io.StringIO()
    with patch.object(display, "console",
                      Console(file=shown, width=200, force_terminal=False)):
        final = _run(agent, "rewrite", [
            _call("read_file", path="test_keep.py"),
            _call("write_file", path="test_keep.py", content="def test_a():\n    pass\n"),
            "Done."])
        runner.finish_agent(agent)
    assert final.count("review these by hand") == 1
    assert shown.getvalue().count("review these by hand") == 1


def test_the_sensitive_files_notice_is_in_the_final_text_for_an_event_sink(tmp_path):
    (tmp_path / "test_keep.py").write_text("def test_a():\n    assert True\n",
                                           encoding="utf-8")
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    agent.on_event = lambda event: None
    final = _run(agent, "rewrite", [
        _call("read_file", path="test_keep.py"),
        _call("write_file", path="test_keep.py", content="def test_a():\n    pass\n"),
        "Done."])
    assert final.count("review these by hand") == 1


def test_the_record_names_a_background_job_that_is_still_running(tmp_path):
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    agent.job_host = LocalJobs(keeps=True)
    registry = MagicMock()
    rows = [
        {"id": "job_1", "kind": "shell", "label": "python server.py",
         "state": "running", "disposition": "with_run",
         "ports": [{"url": "http://localhost:8765"}], "started_at": 1.0},
        {"id": "job_2", "kind": "shell", "label": "done one", "state": "done",
         "started_at": 2.0}]
    registry.list_status.side_effect = lambda kind=None, owner=None: [
        r for r in rows if kind is None or r["kind"] == kind]
    with patch("localm.plugins.coder.background.get_registry", return_value=registry), \
            patch("localm.plugins.coder.jobctl.list_jobs",
                  side_effect=lambda **kw: list(rows)):
        result = _run(agent, "start it", [
            _call("write_file", path="a.txt", content="x\n"), "Started."])
    assert ("1 background job(s) still running: job_1 (python server.py, "
            "http://localhost:8765, stops when this run ends unless the user "
            "keeps it)") in result
    assert "job_2" not in result


def test_the_repl_footer_shows_the_last_test_run():
    from localm.plugins.coder import display
    shown = io.StringIO()
    with patch.object(display, "console",
                      Console(file=shown, width=200, force_terminal=False)):
        display.print_task_footer(turns_used=3, last_test_run="FAILED (exit 1)")
    assert "last test run: FAILED (exit 1)" in shown.getvalue()
