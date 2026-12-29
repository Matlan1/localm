# SPDX-License-Identifier: AGPL-3.0-or-later
"""A call that can change nothing is answered, not put to a person."""
import json
import os
import sys
import threading
import time

import pytest

from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.sessions import CoderSession
from localm.plugins.coder.tools import files

NOTEBOOK = json.dumps({"cells": [{"cell_type": "code", "source": ["key-1\n"], "metadata": {}, "outputs": [],
                                  "execution_count": None}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5})
OWN = {
    "write_file": {"path": "config.json", "content": "{}\n"},
    "edit_file": {"path": "config.json", "old": "key-1", "new": "two"},
    "edit_files": {"edits": [{"path": "config.json", "old": "key-1", "new": "two"}]},
    "patch_file": {"path": "config.json", "diff": "--- a/config.json\n+++ b/config.json\n@@ -1 +1 @@\n-key-1\n+two\n"},
}


class _Backend:
    model_id, native_tools, supports_grammar, last_usage = "m", False, False, {"total_tokens": 0}

    def chat(self, messages, **kw):
        return "Done."

    def chat_stream(self, messages, **kw):
        yield "Done."


def _shut(path):
    """Make *path* unreadable; returns what undoes it."""
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.CreateFileW.restype = ctypes.c_void_p
        handle = k.CreateFileW(str(path), 0x80000000, 0, None, 3, 0, None)
        undo = lambda: k.CloseHandle(ctypes.c_void_p(handle))  # noqa: E731
    else:
        os.chmod(path, 0)
        undo = lambda: os.chmod(path, 0o600)  # noqa: E731
    with pytest.raises(OSError):
        path.read_bytes()
    return undo


@pytest.fixture
def run(tmp_path, monkeypatch):
    """``run(tool, args)``: the result of the call and the questions put, each answered yes."""
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    over = threading.Event()

    def call(tool, args, **settings):
        session = CoderSession(tmp_path, _Backend(), auto_approve=False, auto_verify=False)
        for name, value in settings.items():
            setattr(session.agent, name, value)
        asked = []

        def person():
            while not over.is_set():
                for key, pending in list(session._pending.items()):
                    if session.answer_confirm(key, True):
                        asked.append(pending)
                time.sleep(0.01)
        threading.Thread(target=person, daemon=True).start()
        return session.agent._execute_tool(ToolCall(name=tool, args=args, raw="", start=0, end=0), False), asked
    yield call
    over.set()


@pytest.mark.parametrize("always", [set(), {"search_replace"}])
def test_a_replacement_that_finds_nothing_is_not_asked_about(run, tmp_path, always):
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    result, asked = run("search_replace", {"pattern": "absent", "replacement": "two", "glob": "*.txt"}, always_confirm=always)
    assert (result.ok, asked) == (True, [])
    assert result.output.startswith("No matches for pattern 'absent'.")


@pytest.mark.parametrize("always", [set(), {"search_replace"}])
def test_a_dry_run_of_the_model_is_not_asked_about_and_writes_nothing(run, tmp_path, always):
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    result, asked = run("search_replace", {"pattern": "one", "replacement": "two", "glob": "*.txt", "dry_run": True}, always_confirm=always)
    assert (result.ok, asked) == (True, [])
    assert result.output.startswith("[dry-run] Would replace 1 match(es)")
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one\n"


@pytest.mark.parametrize("pattern, ran", [("absent", []), ("one", ["search_replace"])])
def test_the_projects_programs_run_only_after_a_call_that_was_approved(run, tmp_path, pattern, ran):
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    after = []
    run("search_replace", {"pattern": pattern, "replacement": "two", "glob": "*.txt"},
        _run_post_tool_hooks=lambda call, result, interactive: (after.append(call.name), result)[1])
    assert after == ran


def test_a_replacement_whose_only_file_cannot_be_read_names_it_unasked(run, tmp_path):
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    undo = _shut(tmp_path / "a.txt")
    try:
        result, asked = run("search_replace", {"pattern": "one", "replacement": "two", "glob": "*.txt"})
    finally:
        undo()
    assert asked == []
    assert "could not be read" in result.output and "a.txt" in result.output
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one\n"


def test_a_replacement_that_finds_something_is_asked_about_with_its_change(run, tmp_path):
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    result, asked = run("search_replace", {"pattern": "one", "replacement": "two", "glob": "*.txt"})
    assert result.ok and len(asked) == 1 and "+two" in asked[0].diff
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "two\n"


@pytest.mark.parametrize("shut, said", [(1, "b0.txt"), (6, "b0.txt, b1.txt, b2.txt, b3.txt, b4.txt, ...")])
@pytest.mark.parametrize("always", [set(), {"search_replace"}])
def test_the_question_names_the_files_the_replacement_cannot_read(run, tmp_path, monkeypatch, shut, said, always):
    texts = []
    push = CoderSession._push
    monkeypatch.setattr(CoderSession, "_push", lambda self, event: (texts.append(event), push(self, event))[1])
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    undo = []
    for n in range(shut):
        (tmp_path / f"b{n}.txt").write_text("one\n", encoding="utf-8")
        undo.append(_shut(tmp_path / f"b{n}.txt"))
    try:
        result, asked = run("search_replace", {"pattern": "one", "replacement": "two", "glob": "*.txt"}, always_confirm=always)
    finally:
        for again in undo:
            again()
    question, = [e for e in texts if e["type"] == "confirm_request"]
    assert question["reasons"] == [{"code": "unread", "args": {"files": said}}]
    assert question["exact"] is bool(always) and question["box"] is None
    assert result.ok and len(asked) == 1
    assert [(tmp_path / f).read_text(encoding="utf-8") for f in ("a.txt", "b0.txt")] == ["two\n", "one\n"]


def test_a_file_that_changes_after_the_look_is_not_written_unasked(run, tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("other\n", encoding="utf-8")
    real = files.search_replace_preview

    def look(*args, **kw):
        answer = real(*args, **kw)
        (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
        return answer
    monkeypatch.setattr(files, "search_replace_preview", look)
    result, asked = run("search_replace", {"pattern": "one", "replacement": "two", "glob": "*.txt"})
    assert (result.ok, asked) == (False, [])
    assert "changed while it ran" in result.output
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one\n"


@pytest.mark.parametrize("tool", OWN)
def test_own_data_that_cannot_be_read_is_refused_unasked_and_not_quoted(run, tmp_path, monkeypatch, tool):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text("key-1\n", encoding="utf-8")
    undo = _shut(tmp_path / "config.json")
    try:
        result, asked = run(tool, OWN[tool])
    finally:
        undo()
    assert (result.ok, asked) == (False, [])
    assert "config.json could not be read" in result.output and "key-1" not in result.output
    assert str(tmp_path) not in result.output
    assert (tmp_path / "config.json").read_text(encoding="utf-8") == "key-1\n"


def test_own_data_that_can_be_read_is_still_asked_about(run, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text("{\"a\": 1}\n", encoding="utf-8")
    result, asked = run("edit_file", {"path": "config.json", "old": "\"a\": 1", "new": "\"a\": 2"})
    assert len(asked) == 1 and result.ok


def _agent(tmp_path, events=None, parent=None):
    return Agent(_Backend(), tmp_path, name="a", parent=parent, on_event=events.append if events is not None else None)


def test_a_line_about_a_sub_agents_work_carries_a_phase_and_its_other_lines_none(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    events = []
    top = _agent(tmp_path, events)
    child = _agent(tmp_path, parent=top)
    child.progress_sink, child.work_sink = top.child_progress_sink("w"), top.child_progress_sink("w", work=True)
    child.report_progress = True
    below = child.child_progress_sink("x", work=True)
    events.clear()
    child._say_progress("Loading failed, retrying")
    child._say_progress("write_file(path='test_failed.py')", work=True)
    below("Preparing write_file")
    assert [(e["text"], e.get("phase")) for e in events if e["type"] == "status"] == [
        ("w: Loading failed, retrying", None),
        ("w: write_file(path='test_failed.py')", "w: write_file(path='test_failed.py')"),
        ("w: x: Preparing write_file", "w: x: Preparing write_file")]


def test_the_tool_calls_of_a_sub_agent_are_lines_about_work(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    (tmp_path / "test_failed.py").write_text("x = 1\n", encoding="utf-8")
    child, said, work = _agent(tmp_path), [], []
    child.report_progress, child.progress_sink, child.work_sink = True, said.append, work.append
    child._execute_tool(ToolCall(name="read_file", args={"path": "test_failed.py"}, raw="", start=0, end=0), False)
    assert said == [] and len(work) == 1 and "test_failed.py" in work[0]
