# SPDX-License-Identifier: AGPL-3.0-or-later
"""A JSON call at the end of a reply with no closing tag is a call; one cut
inside its object is unfinished."""

from localm.plugins.coder.parser import parse_tool_calls, unfinished_call

NAMES = {"read_file", "run_shell_background"}


def _calls(text: str):
    found = parse_tool_calls(text, NAMES)
    return found[0] if isinstance(found, tuple) else found


def test_a_complete_object_with_no_closing_tag_is_read_as_a_call():
    for key in ("args", "arguments"):
        text = f'<tool_call>\n{{"name": "read_file", "{key}": {{"path": "a.py"}}}}\n'
        calls = _calls(text)
        assert [(c.name, c.args) for c in calls] == [("read_file", {"path": "a.py"})]
        assert not unfinished_call(text, NAMES)


def test_two_closed_calls_then_an_unclosed_one_are_all_read():
    closed = '<tool_call>\n{"name": "read_file", "args": {"path": "a.py"}}\n</tool_call>\n'
    unclosed = '<tool_call>\n{"name": "read_file", "args": {"path": "b.py"}}\n'
    assert [c.args["path"] for c in _calls(closed + unclosed)] == ["a.py", "b.py"]


def test_a_call_cut_inside_its_object_is_unfinished_and_not_a_call():
    text = '<tool_call>\n{"name": "read_file", "args": {"path": "a.py"'
    assert _calls(text) == []
    assert unfinished_call(text, NAMES) == "read_file"
