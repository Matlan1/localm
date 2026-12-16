# SPDX-License-Identifier: AGPL-3.0-or-later
"""Text in a whole-number tool argument is answered, never passed to int()."""
from unittest.mock import MagicMock, patch

import pytest


def _agent(tmp_path):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "test-model"
    backend.native_tools = False
    with patch("localm.plugins.coder.agent.ProjectMap") as project_map, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        project_map.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path)


def _read(agent, **args):
    call = MagicMock()
    call.name, call.args, call.start, call.end = "read_file", args, 0, 0
    return agent._execute_tool(call, interactive=False)


@pytest.mark.parametrize("name", ["offset", "limit"])
def test_a_range_is_answered_with_what_is_accepted(tmp_path, name):
    (tmp_path / "f.txt").write_text("a\nb\nc\n", encoding="utf-8")
    result = _read(_agent(tmp_path), path="f.txt", **{name: "465,510"})
    assert not result.ok
    assert f"{name}='465,510' is not accepted" in result.output
    assert "one whole number" in result.output
    assert "invalid literal" not in result.output


def test_a_numeric_string_still_reads_those_lines(tmp_path):
    (tmp_path / "f.txt").write_text("a\nb\nc\n", encoding="utf-8")
    result = _read(_agent(tmp_path), path="f.txt", offset="2", limit="1")
    assert result.ok
    assert "<lines>2-2 of 3</lines>" in result.output
