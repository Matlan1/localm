# SPDX-License-Identifier: AGPL-3.0-or-later
"""An edit refused for a syntax error shows the line the parser reports, with
its neighbours, even when that line lies outside the edited region, and names
the likely causes visible in the edit: an unclosed quote, and a header replaced
without the body under it."""

from __future__ import annotations

from localm.plugins.coder.tools.files import tool_edit_file
from localm.plugins.coder.toolchains import resolve_context, using_context

_FILE = (
    "def keep():\n"
    "    return 0\n"
    "\n"
    "\n"
    "def remove(repo, path):\n"
    '    """Remove the worktree at *path*."""\n'
    "    run(repo, path)\n"
    "    return path\n"
    "\n"
    "\n"
    "def after():\n"
    "    return 2\n"
)


def _edit(tmp_path, old, new):
    (tmp_path / "m.py").write_text(_FILE)
    with using_context(resolve_context(tmp_path)):
        return tool_edit_file(tmp_path, "m.py", old, new)


def test_a_replaced_header_whose_old_body_remains_is_named(tmp_path):
    new = (
        "def helper():\n"
        '    existing = """\n'
        "    return existing\n"
        "\n"
        "\n"
        "def remove(repo, path):\n")
    result = _edit(tmp_path, "def remove(repo, path):\n", new)
    assert not result.ok
    out = result.output
    assert "`old` was only the header line `def remove(repo, path):`" in out
    assert "Put the whole old function or block, header and body, in `old`" in out
    assert (tmp_path / "m.py").read_text() == _FILE


def test_an_odd_number_of_triple_quotes_is_named(tmp_path):
    new = 'def remove(repo, path):\n    value = """\n    return value\n'
    result = _edit(tmp_path, "def remove(repo, path):\n", new)
    assert not result.ok
    assert "an odd number" in result.output
    assert "triple-quoted string is opened and not closed" in result.output


def test_the_reported_line_is_shown_with_its_neighbours_outside_the_region(tmp_path):
    near = _edit(tmp_path, "    run(repo, path)\n", '    broken = "abc\n')
    assert not near.ok
    assert "The parser reports line 7, inside the edited region" in near.output
    far = _edit(tmp_path, "    run(repo, path)\n", '    flag = """x\n    run(repo, path)\n')
    assert not far.ok
    assert "The parser reports line 13, outside the edited region" in far.output
    shown = far.output.split("with the edit applied it would read:\n", 1)[1]
    assert "def after():" in shown.split("Likely cause")[0]


def test_a_clean_edit_is_not_burdened_with_a_cause(tmp_path):
    result = _edit(tmp_path, "    return 2\n", "    return 3\n")
    assert result.ok
    assert "Likely cause" not in result.output


def _refusal(kind: str, line: int):
    from localm.plugins.coder.tools.base import ToolResult
    return ToolResult(False, (
        f"Edit NOT applied - m.py is unchanged: the result would have a Python syntax "
        f"error: {kind} (detected at line {line}) (m.py, line {line}). Check it."))


def _breaker_agent():
    from localm.plugins.coder.agent.execution import _ExecutionMixin
    agent = _ExecutionMixin.__new__(_ExecutionMixin)
    agent._consecutive_errors = {}
    agent._global_error_streak = 0
    agent._abort_streak_tool = None
    agent._abort_no_progress = False
    agent._record_error = lambda *a, **k: None
    return agent


def _track(agent, result):
    from localm.plugins.coder.agent.execution import _ExecutionMixin
    from localm.plugins.coder.parser import ToolCall
    call = ToolCall(name="edit_file", args={}, raw="", start=0, end=0)
    return _ExecutionMixin._track_tool_failure(agent, call, result)


def test_the_same_syntax_refusal_again_still_trips_the_streak_breaker():
    agent = _breaker_agent()
    for line in (421, 432, 393, 400):
        _track(agent, _refusal("unterminated string literal", line))
    assert agent._abort_streak_tool == "edit_file"


def test_a_refusal_of_another_kind_than_the_last_is_progress_not_a_repeat():
    agent = _breaker_agent()
    kinds = ["unterminated string literal", "invalid syntax", "unterminated string literal",
             "unexpected indent", "invalid syntax", "unterminated string literal"]
    for n, kind in enumerate(kinds):
        _track(agent, _refusal(kind, 10 + n))
    assert agent._abort_streak_tool is None
    assert agent._consecutive_errors["edit_file"] == 1
