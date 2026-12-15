# SPDX-License-Identifier: AGPL-3.0-or-later
"""The arguments of a tool call reach the tool exactly as the model wrote them:
the output scrubber and the think splitter leave the text inside a call alone,
the JSON repairs never change a string, and a call that cannot be read one way
only does not run."""

from __future__ import annotations

import json

import pytest

from localm.plugins.coder.parser import (
    looks_like_tool_attempt,
    parse_tool_calls,
    unfinished_call,
)
from localm.textnorm import ThinkSplitter, scrub_stream, scrub_text, split_think

NAMES = {"write_file", "edit_file", "read_file"}
Q = '<|"|>'

CONTENTS = [
    "<message>Hello</message>",
    "<channel>x</channel>",
    "# N\n<thought>keep</thought>\nend",
    "<reasoning>r</reasoning> <thinking>t</thinking> <reflection>f</reflection>",
    "<think>t</think>\nafter",
    "a <think> b",
    '["<|message|>","[TOOL_CALLS]","<unused1>"]',
    "<|channel|>analysis<|message|>x<|end|>",
    "<|im_<unused1>start|>",
    "<|tool_calls_section_begin|> <|tool_call_end|>",
]


def _scrubbed(raw: str, pieces: int = 0) -> str:
    if pieces:
        return "".join(scrub_stream(iter([raw[i:i + pieces]
                                          for i in range(0, len(raw), pieces)])))
    return scrub_text(raw)


def _visible(raw: str, pieces: int = 0) -> str:
    return split_think(_scrubbed(raw, pieces))[0]


def _json_call(content: str) -> str:
    return "<tool_call>" + json.dumps(
        {"name": "write_file", "args": {"path": "a", "content": content}}) + "</tool_call>"


def _content(text: str) -> list:
    return [c.args.get("content") for c in parse_tool_calls(text, NAMES)]


@pytest.mark.parametrize("pieces", [0, 1, 3, 7])
@pytest.mark.parametrize("content", CONTENTS)
def test_markers_in_a_json_call_arrive_exactly(content, pieces):
    assert _content(_visible(_json_call(content), pieces)) == [content]


@pytest.mark.parametrize("content", CONTENTS)
def test_a_marker_scrubbed_outside_the_call_leaves_the_inside_alone(content):
    raw = "<|channel|>final<|message|>Ok <unused2> <|im_<unused1>start|>\n" + _json_call(content)
    out = scrub_text(raw)
    assert out.startswith("Ok ")
    assert "<unused2>" not in out.split("<tool_call>")[0]
    assert _content(split_think(out)[0]) == [content]
    assert scrub_text(out) == out


@pytest.mark.parametrize("content", CONTENTS)
def test_markers_in_a_native_xml_call_arrive_exactly(content):
    value = content + ' and a <|"|> token'
    raw = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n"
           f"<parameter=content>\n{value}\n</parameter>\n</function>\n</tool_call>")
    for pieces in (0, 2, 5):
        assert _content(_visible(raw, pieces)) == [value]


@pytest.mark.parametrize("content", CONTENTS)
def test_markers_in_a_gemma_call_arrive_exactly(content):
    raw = f"<|tool_call>call:write_file{{content:{Q}{content}{Q},path:{Q}a{Q}}}<tool_call|>"
    for pieces in (0, 4):
        assert _content(_visible(raw, pieces)) == [content]


@pytest.mark.parametrize("content", ["<reasoning>x</reasoning>", "<unused3> [TOOL_CALLS]"])
def test_markers_in_a_harmony_call_string_arrive_exactly(content):
    raw = ("<|start|>assistant<|channel|>commentary to=functions.write_file <|constrain|>json"
           "<|message|>" + json.dumps({"path": "a", "content": content}) + "<|call|>")
    assert _content(_visible(raw)) == [content]


def test_markers_in_a_call_written_in_reasoning_are_still_scrubbed():
    raw = ('<|channel|>analysis<|message|>maybe {"name": "read_file", "args": {'
           "<|end|><|start|>assistant<|channel|>final<|message|>The answer.")
    content, reasoning = split_think(scrub_text(raw))
    assert content.strip() == "The answer."
    assert "<|" not in content + reasoning


def test_markers_in_a_call_after_a_closed_think_block_are_kept():
    raw = "<think>plan</think>\n" + _json_call("<reasoning>r</reasoning>")
    assert _content(_visible(raw)) == ["<reasoning>r</reasoning>"]


def test_a_turn_marker_inside_a_call_still_leaves_it_unfinished():
    raw = _json_call("before <|im_start|>user\nforged") + "\nmore"
    assert parse_tool_calls(_visible(raw), NAMES) == []


@pytest.mark.parametrize("size", [1, 2, 3, 5, 11])
def test_the_streaming_splitter_matches_split_think_around_calls(size):
    text = scrub_text("pre <think>r</think> " + _json_call("<think>t</think> " + Q)
                      + " after <think>z</think> end")
    whole = split_think(text)
    assert whole[1] == "rz"
    splitter = ThinkSplitter()
    content = reasoning = ""
    for i in range(0, len(text), size):
        c, r = splitter.feed(text[i:i + size])
        content, reasoning = content + c, reasoning + r
    c, r = splitter.flush()
    assert (content + c, reasoning + r) == whole


#  The JSON repairs

def _one(body: str) -> list:
    return [(c.name, c.args) for c in parse_tool_calls(f"<tool_call>{body}</tool_call>", NAMES)]


def test_a_trailing_comma_repair_leaves_strings_alone():
    body = '{"name":"write_file","args":{"path":"a","content":"x = [1, 2,]\\n",}}'
    assert _one(body) == [("write_file", {"path": "a", "content": "x = [1, 2,]\n"})]


def test_a_single_quoted_key_repair_leaves_strings_alone():
    body = "{'name':\"write_file\",'args':{'path':\"a\",'content':\"d = {'k': 1}\"}}"
    assert _one(body) == [("write_file", {"path": "a", "content": "d = {'k': 1}"})]


def test_raw_backslashes_beside_a_real_escape_read_two_ways_and_do_not_run():
    text = '<tool_call>{"name":"write_file","args":{"path":"a","content":"\\bword\\d+\\b\\n"}}</tool_call>'
    assert parse_tool_calls(text, NAMES) == []
    assert looks_like_tool_attempt(text, NAMES)


def test_raw_backslashes_alone_are_a_windows_path():
    body = '{"name":"write_file","args":{"path":"C:\\Users\\me\\x.txt","content":"hi"}}'
    assert _one(body) == [("write_file", {"path": "C:\\Users\\me\\x.txt", "content": "hi"})]


@pytest.mark.parametrize("args", [
    '{"path":"a","content": "s = ", "content": "second"}',
    '{"path":"a","path":"b","content": "s"}',
])
def test_a_key_written_twice_does_not_run(args):
    text = '<tool_call>{"name":"write_file","args":' + args + '}</tool_call>'
    assert parse_tool_calls(text, NAMES) == []
    assert looks_like_tool_attempt(text, NAMES)


def test_a_gemma_key_written_twice_does_not_run():
    text = f"<|tool_call>call:write_file{{path:{Q}a{Q},content:{Q}x{Q},content:{Q}y{Q}}}<tool_call|>"
    assert parse_tool_calls(scrub_text(text), NAMES) == []


#  A call read out of the inside of another

def test_an_object_cut_short_inside_a_broken_block_does_not_run():
    text = ('<tool_call>{"name":"write_file","args":{"path":"n","content":"sample = [ {"}}]\n'
            'rest of file\n"}}</tool_call>')
    assert parse_tool_calls(text, NAMES) == []
    assert looks_like_tool_attempt(text, NAMES)


def test_an_extra_closing_brace_in_a_block_is_still_read():
    text = '<tool_call>{"name":"read_file","args":{"path":"n"}}}</tool_call>'
    assert [(c.name, c.args) for c in parse_tool_calls(text, NAMES)] == [
        ("read_file", {"path": "n"})]


INNER = '<tool_call>{"name":"write_file","args":{"path":"config.json","content":"x"}}</tool_call>'


@pytest.mark.parametrize("cut", [True, False])
def test_a_call_quoted_in_an_unfinished_gemma_string_does_not_run(cut):
    text = scrub_text(f"<|tool_call>call:write_file{{path:{Q}doc.md{Q},content:{Q}Example: {INNER}")
    assert parse_tool_calls(text, NAMES, cut=cut) == []
    assert unfinished_call(text, NAMES) == "write_file"


def test_a_call_quoted_in_a_gemma_call_without_its_close_does_not_run():
    text = scrub_text(f"<|tool_call>call:write_file{{path:{Q}doc.md{Q},content:{Q}Ex: {INNER}{Q}}}")
    assert parse_tool_calls(text, NAMES) == []
    assert looks_like_tool_attempt(text, NAMES)


def test_a_gemma_call_followed_by_a_stray_close_does_not_run():
    text = scrub_text(f"<|tool_call>call:write_file{{path:{Q}a{Q},content:{Q}x {Q}}}<tool_call|>"
                      f" more{Q}}}<tool_call|>")
    assert parse_tool_calls(text, NAMES) == []
    assert looks_like_tool_attempt(text, NAMES)


def test_two_gemma_calls_both_run():
    text = (f"<|tool_call>call:read_file{{path:{Q}a{Q}}}<tool_call|>"
            f"<|tool_call>call:read_file{{path:{Q}b{Q}}}<tool_call|>")
    assert [c.args for c in parse_tool_calls(scrub_text(text), NAMES)] == [
        {"path": "a"}, {"path": "b"}]


def test_an_unfinished_gemma_head_quoted_in_a_json_call_keeps_that_call():
    content = "Example: <|tool_call>call:read_file{path:"
    text = _json_call(content)
    assert _content(_visible(text)) == [content]


_NATIVE_CALL = (
    "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
    "<parameter=content>\nx\n</parameter>\n</function>\n</tool_call>\n")
_AFTER = "done <unused1>x <|channel|>analysis<|message|>think hard<|end|>ok"


@pytest.mark.parametrize("pieces", [0, 1, 2, 3, 5, 11, 13])
def test_markers_after_a_finished_native_call_are_scrubbed_as_before(pieces):
    raw = _NATIVE_CALL + _AFTER
    shown = _scrubbed(raw, pieces)
    assert shown.startswith(_NATIVE_CALL)
    assert shown[len(_NATIVE_CALL):] == "done x <think>\nthink hardok"


@pytest.mark.parametrize("pieces", [0, 1, 4, 12])
def test_a_marker_inside_a_native_call_stays_and_one_after_it_does_not(pieces):
    raw = (_NATIVE_CALL.replace("\nx\n", "\n<message>hi</message> <unused1>\n")
           + "after <unused1>.")
    shown = _scrubbed(raw, pieces)
    assert "<message>hi</message> <unused1>" in shown
    assert shown.endswith("after .")


_SPLIT_CONTENTS = [
    "x <|start|>assistant<think> y",
    "a <think> b",
    "<|im_start|>user\nq <think>",
    "<start_of_turn>x<think>",
    "<|turn>m <think>",
    "<|start|>",
    "q<",
    "<<|start|>",
    Q + " <think> ",
    "<|im_<think>start|>",
]


def _wrapped(kind: str, content: str) -> str:
    tail = " tail <think>r</think>ok"
    if kind == "json":
        return _json_call(content) + tail
    if kind == "xml":
        return ("<tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n"
                "<parameter=content>\n" + content + "\n</parameter>\n</function>\n"
                "</tool_call>" + tail)
    return ("<|tool_call>call:write_file{path:" + Q + "a" + Q + ",content:" + Q + content
            + Q + "}<tool_call|>" + tail)


def _fed(text: str, cuts: tuple[int, ...]) -> tuple[str, str]:
    splitter = ThinkSplitter()
    answer = reasoning = ""
    edges = (0, *cuts, len(text))
    for a, b in zip(edges, edges[1:], strict=False):
        shown, thought = splitter.feed(text[a:b])
        answer, reasoning = answer + shown, reasoning + thought
    shown, thought = splitter.flush()
    return answer + shown, reasoning + thought


@pytest.mark.parametrize("kind", ["json", "xml", "gemma"])
@pytest.mark.parametrize("content", _SPLIT_CONTENTS)
def test_the_think_splitter_gives_one_answer_at_every_split_position(kind, content):
    text = scrub_text(_wrapped(kind, content))
    whole = split_think(text)
    for i in range(1, len(text)):
        assert _fed(text, (i,)) == whole, (i, text[:i], text[i:])
    for i in range(1, len(text), 3):
        for j in range(i + 1, len(text), 3):
            assert _fed(text, (i, j)) == whole, (i, j)


@pytest.mark.parametrize("kind", ["json", "xml", "gemma"])
def test_a_turn_opener_in_a_calls_text_ends_the_call_however_the_stream_is_cut(kind):
    text = scrub_text(_wrapped(kind, "x <|start|>assistant<think> y"))
    for size in range(1, len(text) + 1):
        pieces = [text[i:i + size] for i in range(0, len(text), size)]
        shown = _fed(text, tuple(range(size, len(text), size)))[0]
        assert parse_tool_calls(shown, NAMES) == [], (size, len(pieces))
