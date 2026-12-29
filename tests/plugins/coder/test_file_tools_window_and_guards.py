# SPDX-License-Identifier: AGPL-3.0-or-later
"""read_file's size follows the agent's context window, an edit that changes
nothing is refused, and a rewrite that guts a test file is flagged."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools.files import (
    edit_call_refusal,
    plan_edit_files,
    tool_edit_file,
    tool_edit_files,
    tool_patch_file,
    tool_write_file,
)

_IDENTICAL = "old and new are identical: nothing changed"


def _make_agent(tmp_path: Path, window):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "test-model"
    backend.native_tools = False
    backend.supports_grammar = False
    backend.last_usage = {}
    backend.context_capacity.return_value = window
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path, auto_approve=True)
    agent._audit = MagicMock()
    return agent


def _read(agent, path="big.py", **args):
    call = ToolCall(name="read_file", args={"path": path, **args}, raw="", start=0, end=0)
    return agent._execute_tool(call, interactive=False)


def _big_source(tmp_path: Path) -> str:
    text = "".join(f"def f{i}(x):\n    return x + {i}  # padding padding\n" for i in range(400))
    assert 20_000 < len(text) < 30_000
    (tmp_path / "big.py").write_text(text, encoding="utf-8")
    return text


def test_read_file_returns_a_whole_file_when_the_window_is_large(tmp_path):
    text = _big_source(tmp_path)
    res = _read(_make_agent(tmp_path, 32_768))
    assert res.ok and not res.truncated
    assert "".join(f"{n}\t{line}" for n, line in enumerate(text.splitlines(keepends=True), 1)) in res.output
    assert "truncated" not in res.summary


def test_read_file_keeps_8000_when_the_window_is_unknown(tmp_path):
    _big_source(tmp_path)
    for window in (None, 0, "unknown"):
        res = _read(_make_agent(tmp_path, window))
        assert res.truncated, window
        assert "[file truncated - lines" in res.output
        assert len(res.output) < 9_500


def test_read_file_truncated_mark_is_not_in_the_summary(tmp_path):
    _big_source(tmp_path)
    res = _read(_make_agent(tmp_path, None))
    assert res.truncated
    assert "(truncated)" not in res.summary
    res = _read(_make_agent(tmp_path, None), offset=1)
    assert "(truncated)" not in res.summary


def test_read_file_cuts_a_file_larger_than_the_window_share(tmp_path):
    (tmp_path / "huge.txt").write_text("x" * 60_000, encoding="utf-8")
    res = _read(_make_agent(tmp_path, 32_768), "huge.txt")
    assert res.truncated
    assert 30_000 < len(res.output) < 34_000


def test_a_direct_call_keeps_the_default_limit(tmp_path):
    from localm.plugins.coder.tools import tool_read_file
    _big_source(tmp_path)
    assert tool_read_file(tmp_path, "big.py").truncated


def test_edit_file_refuses_identical_old_and_new(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("alpha\nbeta\n", encoding="utf-8")
    res = tool_edit_file(tmp_path, "a.txt", "alpha", "alpha")
    assert not res.ok
    assert _IDENTICAL in res.output
    assert f.read_text(encoding="utf-8") == "alpha\nbeta\n"
    assert edit_call_refusal(tmp_path, "edit_file",
                             {"path": "a.txt", "old": "beta", "new": "beta"}) == _IDENTICAL


def test_edit_files_refuses_identical_old_and_new_and_writes_nothing(tmp_path):
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta\n", encoding="utf-8")
    edits = [{"path": "a.txt", "old": "alpha", "new": "ALPHA"},
             {"path": "b.txt", "old": "beta", "new": "beta"}]
    res = tool_edit_files(tmp_path, edits)
    assert not res.ok and _IDENTICAL in res.output
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "alpha\n"
    plan = plan_edit_files(tmp_path, edits)
    assert isinstance(plan, str) and _IDENTICAL in plan
    assert edit_call_refusal(tmp_path, "edit_files", {"edits": edits}) == plan


def test_a_real_edit_is_still_applied(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("alpha\n", encoding="utf-8")
    assert tool_edit_file(tmp_path, "a.txt", "alpha", "beta").ok
    assert f.read_text(encoding="utf-8") == "beta\n"


def _tests_module(n: int) -> str:
    return "".join(f"def test_case_{i}():\n    assert {i} == {i}\n\n" for i in range(n))


def test_rewriting_a_test_file_to_under_half_its_tests_is_flagged(tmp_path):
    f = tmp_path / "test_things.py"
    f.write_text(_tests_module(12), encoding="utf-8")
    res = tool_write_file(tmp_path, "test_things.py", _tests_module(2))
    assert res.ok
    assert "removed 10 of 12 tests" in res.summary
    assert "[test count]" in res.output and "10 of 12" in res.output


def test_rewriting_a_test_file_to_half_or_more_is_not_flagged(tmp_path):
    f = tmp_path / "test_things.py"
    f.write_text(_tests_module(12), encoding="utf-8")
    for keep in (11, 6):
        f.write_text(_tests_module(12), encoding="utf-8")
        res = tool_write_file(tmp_path, "test_things.py", _tests_module(keep))
        assert "removed" not in res.summary, keep
        assert "[test count]" not in res.output, keep


def test_no_test_count_note_when_either_side_does_not_parse(tmp_path):
    f = tmp_path / "test_things.py"
    f.write_text(_tests_module(12), encoding="utf-8")
    res = tool_write_file(tmp_path, "test_things.py", "def test_a(:\n")
    assert "removed" not in res.summary and "[test count]" not in res.output
    f.write_text("def test_a(:\n" + _tests_module(12), encoding="utf-8")
    res = tool_write_file(tmp_path, "test_things.py", _tests_module(1))
    assert "removed" not in res.summary and "[test count]" not in res.output


def test_no_test_count_note_for_a_non_test_file_or_another_language(tmp_path):
    (tmp_path / "helpers.py").write_text(_tests_module(12), encoding="utf-8")
    res = tool_write_file(tmp_path, "helpers.py", _tests_module(1))
    assert "removed" not in res.summary
    (tmp_path / "a.test.js").write_text("test('a', () => {});\n" * 12, encoding="utf-8")
    res = tool_write_file(tmp_path, "a.test.js", "test('a', () => {});\n")
    assert "removed" not in res.summary


def test_edit_file_edit_files_and_patch_file_flag_a_gutted_test_file(tmp_path):
    body = _tests_module(12)
    f = tmp_path / "test_things.py"
    f.write_text(body, encoding="utf-8")
    keep = _tests_module(2)
    res = tool_edit_file(tmp_path, "test_things.py", body, keep)
    assert res.ok and "removed 10 of 12 tests" in res.summary

    f.write_text(body, encoding="utf-8")
    res = tool_edit_files(tmp_path, [{"path": "test_things.py", "old": body, "new": keep}])
    assert res.ok and "removed 10 of 12 tests" in res.summary

    f.write_text(body, encoding="utf-8")
    import difflib
    diff = "".join(difflib.unified_diff(
        body.splitlines(True), keep.splitlines(True), "a/test_things.py", "b/test_things.py"))
    res = tool_patch_file(tmp_path, "test_things.py", diff)
    assert res.ok and "removed 10 of 12 tests" in res.summary
