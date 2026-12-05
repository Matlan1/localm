# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run_tests call that finds no test checks nothing: the code it was meant to
check stays unverified, and the answer's session record says which files were
not tested."""

from __future__ import annotations

import dataclasses

from unittest.mock import patch

from localm.plugins.coder.tools.base import ToolResult
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml

_NO_TESTS = ToolResult(ok=True, output="<status>no tests found</status>",
                       summary="tests no tests found")
_PASSED = ToolResult(ok=True, output="<status>passed</status>", summary="tests passed",
                     tests_ran=True)


def _run(tmp_path, test_result):
    replies = [_xml("write_file", path="game.py", content="print('hi')\n"),
               _xml("run_tests"), "It is verified and works."]
    agent = _agent(tmp_path, _Backend(replies), on_event=lambda e: None)
    import localm.plugins.coder.agent as agent_mod
    real = agent_mod.TOOL_REGISTRY["run_tests"]
    fake = dataclasses.replace(real, fn=lambda *a, **k: test_result)
    with patch.dict(agent_mod.TOOL_REGISTRY, {"run_tests": fake}):
        result = agent.run_task("write game.py")
    return agent, result


def test_an_answer_after_a_run_that_found_no_tests_names_the_untested_file(tmp_path):
    agent, result = _run(tmp_path, _NO_TESTS)
    assert "not tested since they were last changed: game.py" in result
    assert agent._unverified_writes == {"game.py"}


def test_an_answer_after_tests_passed_has_no_untested_line(tmp_path):
    agent, result = _run(tmp_path, _PASSED)
    assert "not tested since" not in result
    assert agent._unverified_writes == set()


def test_the_untested_files_are_what_the_record_names(tmp_path):
    agent, result = _run(tmp_path, _NO_TESTS)
    assert agent.untested_files() == ["game.py"]
    (tmp_path / "game.py").unlink()
    assert agent.untested_files() == []
    other = tmp_path / "other"
    other.mkdir()
    tested, _ = _run(other, _PASSED)
    assert tested.untested_files() == []
