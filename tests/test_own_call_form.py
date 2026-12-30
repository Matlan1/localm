# SPDX-License-Identifier: AGPL-3.0-or-later
"""A program's tools on a model whose template teaches Qwen's own call form: the model is
told, held to and read in that form on every route, and the program gets the call typed
by its schema, or as far as written when the model breaks it."""

from __future__ import annotations

import json

import pytest

from localm.inference import tool_request as tr
from localm.inference.tool_calling import OPEN_TAG, ToolChoice, validate_tools
from localm.inference.tool_formats import QWEN3_CODER_XML, value_types
from localm.inference.tool_request import QwenToolRequest, ToolRequest, tool_request
from tests._gbnf_matcher import Grammar
from tests.test_broken_tool_calls import ask, openai_calls
from tests.test_chat_tools import Served, deltas, finish_of, home, pieces  # noqa: F401
from tests.test_tool_format_grammar_real import check  # noqa: F401

QWEN = "qwen3_coder_xml"
PARAMS = {"type": "object", "required": ["cmd"], "$defs": {
    "Tags": {"type": "array", "items": {"type": "string"}},
    "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, {"type": "string"}]}}, "properties": {
    "cmd": {"type": "string"},
    "wait": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "mode": {"enum": ["fast", "slow"]},
    "tags": {"$ref": "#/$defs/Tags"},
    "level": {"enum": [1, 2]},
    "any": {},
    "loop": {"$ref": "#/$defs/Loop"}}}
RUN = {"type": "function", "function": {"name": "run", "description": "Runs it", "parameters": PARAMS}}
PING = {"type": "function", "function": {"name": "ping"}}
CODE = 'python3 -c "\nimport csv\nprint(\'a\', "<div>")\n"'


def params(**values):
    return "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in values.items())


def own(name="run", body=None, **values):
    return (f"<tool_call>\n<function={name}>\n{params(**values) if body is None else body}"
            "</function>\n</tool_call>")


def request(*tools, kind="auto", name=None, parallel=True, **extra) -> ToolRequest:
    return tool_request(validate_tools(list(tools or (RUN, PING))), ToolChoice(kind, name),
                        parallel, tool_format=QWEN, **{"reasoning": False, **extra})


def read(text, step=None, cut=False, **extra):
    stream = request(**extra).reader()
    step = step or max(1, len(text))
    events = [e for i in range(0, len(text), step) for e in stream.feed(text[i:i + step])]
    out: list = []
    for kind, value in events + stream.finish(cut):
        if kind == "text" and out and isinstance(out[-1], str):
            out[-1] += value
        else:
            out.append(value if kind == "text" else
                       (value.name, value.raw if value.broken else value.arguments))
    return out


@pytest.fixture
def qwen(monkeypatch):
    monkeypatch.setattr(tr, "engine_tool_format", lambda engine: (QWEN, False))


# ------------------------------------------------------------------ reading


WHOLE = {
    "every kind of value": (
        "Hi. " + own(cmd=CODE, wait="5", mode="fast", tags='["a", "b"]', level="2", any="7"),
        ["Hi. ", ("run", {"cmd": CODE, "wait": 5, "mode": "fast", "tags": ["a", "b"],
                          "level": 2, "any": "7"})]),
    "null by a choice of types": (own(cmd="a", wait="null"), [("run", {"cmd": "a", "wait": None})]),
    "a schema that points to itself": (own(cmd="a", loop="5"), [("run", {"cmd": "a", "loop": "5"})]),
    "no tag in front": (own(cmd="ls").removeprefix("<tool_call>\n"), [("run", {"cmd": "ls"})]),
    "no tag at all": (own(cmd="ls").removeprefix("<tool_call>\n").removesuffix("\n</tool_call>"),
                      [("run", {"cmd": "ls"})]),
    "two calls": (own("ping") + "\n" + own(cmd="a"), [("ping", {}), ("run", {"cmd": "a"})]),
    "a call in JSON": ('<tool_call>\n{"name": "ping", "arguments": {}}\n</tool_call>', [("ping", {})]),
    "the closing tag inside a line": (own(cmd="echo '</parameter>' x\nand </parameter>\tz"),
                                      [("run", {"cmd": "echo '</parameter>' x\nand </parameter>\tz"})]),
    "all on one line": ("<tool_call><function=run><parameter=cmd>ls</parameter><parameter=wait>5"
                        "</parameter></function></tool_call>", [("run", {"cmd": "ls", "wait": 5})]),
    "without the end of the function": (own(cmd="a").replace("</function>\n", ""), [("run", {"cmd": "a"})]),
    "an empty value": (own(body="<parameter=cmd>\n</parameter>\n"), [("run", {"cmd": ""})]),
    "blank lines kept": (own(cmd="\n a \n"), [("run", {"cmd": "\n a \n"})]),
    "text after it": (own("ping") + "\nDone.", [("ping", {}), "Done."]),
    "a function not offered": (own("nope", cmd="a"), [own("nope", cmd="a")]),
    "the form in prose": ("Write <function=ping> or <function=x>. <func",
                          ["Write <function=ping> or <function=x>. <func"]),
    "a head at the end": ("See <function=ping>", ["See <function=ping>"]),
}
BROKEN = {
    "text after the end of a value": (
        own(cmd="a\n</parameter>\nmore"), '{"cmd":"a\\n</parameter>\\nm'),
    "a parameter twice": (own(body=params(cmd="a") + params(cmd="b")), '{"cmd":"a\\n</parameter>\\n<'),
    "cut in a value": (own(wait="5", cmd='x "y')[:-len("\n</parameter>\n</function>\n</tool_call>")],
                       '{"wait":5,"cmd":"x \\"y'),
    "cut after the name": ("<tool_call>\n<function=run>\n", "{"),
    "cut between values": ("<tool_call>\n<function=run>\n" + params(cmd="a"),
                           '{"cmd":"a\\n</parameter>\\n'),
}


@pytest.mark.parametrize("step", [None, 1, 3, 7])
@pytest.mark.parametrize("case", WHOLE)
def test_a_call_is_read_and_typed_by_its_schema(case, step):
    text, want = WHOLE[case]
    assert read(text, step) == want


@pytest.mark.parametrize("step", [None, 1, 3, 7])
@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_call_is_told_as_far_as_written(case, step):
    text, raw = BROKEN[case]
    assert read(text, step) == [("run", raw)]
    with pytest.raises(ValueError):
        json.loads(raw)


@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_call_reads_back_as_itself(case):
    stream = request().reader()
    [(_kind, first)] = stream.feed(BROKEN[case][0]) + stream.finish()
    again = request().reader()
    [(_kind, second)] = again.feed(first.block()) + again.finish()
    assert second.raw == first.raw


def test_the_position_of_the_text_is_that_in_the_reply():
    text = "Say <b> " + own(cmd="a") + "\nend"
    stream = request().reader()
    seen = []
    for ch in text:
        stream.feed(ch)
        seen += stream.spans
    stream.finish()
    assert "".join(text[a:b] for a, b in [*seen, *stream.spans]) == "Say <b> end"


@pytest.mark.parametrize("schema, types", [
    ({"$ref": "#/$defs/Tags"}, ["array"]), ({"const": True}, ["boolean"]),
    ({"enum": ["a", None]}, ["string", "null"]), ({"allOf": [{"description": "x"}, {"type": "number"}]}, ["number"]),
    ({"oneOf": [{"type": "integer"}, {}]}, []), ({"$ref": "#/nowhere"}, []),
    ({"$ref": "https://example.org/x"}, []), (True, []), ({"type": ["integer", "null"]}, ["integer", "null"])])
def test_the_types_a_schema_allows(schema, types):
    assert value_types(schema, PARAMS) == types


# ------------------------------------------------------------------ grammar


def grammar(*tools, **extra) -> Grammar:
    return Grammar(request(*tools, **extra).grammar()[0])


@pytest.mark.parametrize("case", ["every kind of value", "null by a choice of types", "no tag in front",
                                  "no tag at all", "two calls", "the closing tag inside a line",
                                  "an empty value", "blank lines kept"])
def test_the_grammar_takes_what_the_reader_reads(case):
    text = WHOLE[case][0].removeprefix("Hi. ")
    assert grammar().accepts(text)


@pytest.mark.parametrize("text", [
    own(cmd="a", wait="soon"), own(cmd="a", mode="medium"), own(cmd="a", tags="a, b"), own(cmd="a", level="3"),
    own(wait="5"), own("nope"), own(cmd="a", other="b"), own("ping", cmd="a"), own(cmd="a") + "\nDone.",
    '<tool_call>\n{"name": "ping", "arguments": {}}\n</tool_call>'])
def test_the_grammar_holds_names_types_and_required_values(text):
    assert not grammar().accepts(text)


def test_required_values_first_or_in_the_order_of_the_schema():
    schema = {"type": "object", "required": ["b", "c"],
              "properties": {k: {"type": "string"} for k in "abcd"}}
    g = grammar({"type": "function", "function": {"name": "run", "parameters": schema}})
    for keys in ("abcd", "bc", "cb", "bcad", "cbd", "abc"):
        assert g.accepts(own(**dict.fromkeys(keys, "x"))), keys
    for keys in ("ab", "", "acb", "bcda"):
        assert not g.accepts(own(**dict.fromkeys(keys, "x"))), keys


def test_one_call_only_when_asked():
    assert not grammar(parallel=False).accepts(own("ping") + "\n" + own("ping"))
    assert grammar(parallel=False).accepts(own("ping"))


def test_a_value_may_break_out_after_its_end_but_not_inside():
    g = grammar()
    tail = "\n</parameter>\n</function>\n</tool_call>"
    assert g.accepts(own(cmd="a\n</parameter>\nmore") + tail)
    assert not g.accepts(own(cmd="a", wait="5\n</parameter> 6"))


@pytest.mark.parametrize("tool", [
    {"name": "run", "parameters": {"type": "object", "properties": {"a": {"pattern": "x", "type": "string"}}}},
    {"name": "run", "parameters": {"$ref": "#"}},
    {"name": "run", "parameters": {"type": "object", "properties": {"a": {"$ref": "#/x"}}}},
    {"name": "run", "parameters": {"type": "object", "properties": {"a": {"enum": []}}, "required": ["b"]}},
    {"name": "run", "parameters": {}}])
def test_a_hostile_schema_still_gives_a_grammar(tool):
    assert request({"type": "function", "function": tool}).grammar()[0].startswith("root ::= ")


def test_large_tool_sets_keep_their_names():
    many = [{"type": "function", "function": {"name": f"tool_{i}", "parameters": {
        "type": "object", "properties": {f"p{i}_{j}": {"enum": ["x" * 40 + str(k) for k in range(3)]}
                                         for j in range(8)}}}} for i in range(60)]
    g = grammar(*many)
    assert g.accepts(own("tool_7", p7_1="x" * 40 + "1")) and not g.accepts(own("tool_70"))


def test_the_real_engine_takes_the_grammar(check):  # noqa: F811
    text, triggers = request().grammar()[0], request().grammar()[2]
    good = [own(cmd=CODE, wait="5"), own(cmd="a", tags='["x"]'), own("ping") + "\n" + own("ping"),
            own(cmd="echo '</parameter>' x")]
    got = check([(text, t) for t in good] + [("root ::= [a]", "b")]
                + [(text, own(cmd="a", wait="soon")), (text, own(cmd="a\n</parameter>\nmore")),
                   (text, "I will look. " + own(cmd="ls").removeprefix("<tool_call>\n"), triggers)])
    assert all(r["valid"] for r in got), got
    assert all(r["accepted"] and r["can_end"] for r in got[:4]), got
    assert not got[4]["accepted"] and not got[5]["accepted"], got
    assert got[6]["accepted"] and got[7]["accepted"] and got[7]["can_end"], got


# ------------------------------------------------------------------ what the model is told


def test_the_form_and_the_tools_stand_in_the_system_prompt():
    [system, user] = request().render([{"role": "user", "content": "go"}])
    assert user == {"role": "user", "content": "go"}
    assert "<function=FUNCTION_NAME>" in system["content"] and '"name": "run"' in system["content"]
    assert '{"name": <function-name>' not in system["content"]


@pytest.mark.parametrize("arguments, text", [
    ('{"cmd": "a\\nb", "wait": 5}', own(cmd="a\nb", wait="5")),
    ("", own()),
    ('{"cmd": "a\\n</parameter>\\nb"}', '<tool_call>\n{"name": "run", "arguments": {"cmd": "a\\n</parameter>\\nb"}}\n</tool_call>'),
    ('{"$filter": "a"}', '<tool_call>\n{"name": "run", "arguments": {"$filter": "a"}}\n</tool_call>'),
    ('{"cmd": "a', '<tool_call>\n{"name": "run", "arguments": {"cmd": "a}\n</tool_call>')])
def test_an_earlier_call_is_written_in_the_form_when_it_carries_it(arguments, text):
    call = {"id": "1", "type": "function", "function": {"name": "run", "arguments": arguments}}
    out = request().render([{"role": "assistant", "content": None, "tool_calls": [call]},
                            {"role": "tool", "content": "ok", "tool_call_id": "1"}])
    assert out[1]["content"] == text
    assert out[2]["content"] == "<tool_response>\nok\n</tool_response>"


def test_which_form_a_model_gets():
    odd = {"type": "function", "function": {"name": "find", "parameters": {
        "type": "object", "properties": {"$filter": {"type": "string"}}}}}
    assert isinstance(request(), QwenToolRequest)
    assert type(request(odd)) is ToolRequest
    tools = validate_tools([RUN])
    for other in (None, "json", "harmony"):
        assert type(tool_request(tools, ToolChoice("auto"), tool_format=other)) is ToolRequest


def test_a_call_without_the_tag_starts_the_grammar_only_where_nothing_is_thought_first():
    assert len(request().grammar()[2]) == 2
    assert len(request(reasoning=True).grammar()[2]) == 1 == len(request(reasoning=None).grammar()[2])


def test_the_coder_writes_the_same_form():
    assert QWEN3_CODER_XML.render_call("run", {"cmd": "a", "wait": 5}) == own(cmd="a", wait="5")


# ------------------------------------------------------------------ the routes


def test_chat_returns_the_call(home, qwen):  # noqa: F811
    served = Served(pieces("Let me see. " + own(cmd=CODE, wait="5")))
    body = served.chat(tools=[RUN, PING]).json()["choices"][0]
    [call] = openai_calls(body["message"])
    assert json.loads(call["function"]["arguments"]) == {"cmd": CODE, "wait": 5}
    assert body["message"]["content"] == "Let me see. " and body["finish_reason"] == "tool_calls"
    messages, kwargs = served.last
    assert "<function=FUNCTION_NAME>" in messages[0]["content"]
    assert kwargs["grammar_lazy"] and len(kwargs["grammar_triggers"]) == 2 and "tool_names" not in kwargs


def test_streamed_chat_sends_it_whole(home, qwen):  # noqa: F811
    r = Served(pieces("Hm. " + own(cmd=CODE), 1)).chat(tools=[RUN], stream=True)
    [call] = [c for d in deltas(r) for c in d.get("tool_calls") or []]
    assert json.loads(call["function"]["arguments"]) == {"cmd": CODE}
    assert "".join(d.get("content") or "" for d in deltas(r)) == "Hm. " and finish_of(r) == "tool_calls"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("route", ["responses", "messages", "ollama"])
def test_every_other_route_carries_the_call(home, qwen, route, stream):  # noqa: F811
    served = Served(pieces(own(cmd="ls -la", wait="5")))
    r = ask(served, route, stream, RUN)
    assert r.status_code == 200, r.text
    assert "ls -la" in r.text and "<parameter" not in r.text and "not passed on" not in r.text
    assert "<function=FUNCTION_NAME>" in served.last[0][0]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_broken_call_reaches_the_program_unfinished(home, qwen, stream):  # noqa: F811
    r = Served(pieces(own(cmd="a\n</parameter>\nmore"))).chat(tools=[RUN], stream=stream)
    calls = ([c for d in deltas(r) for c in d.get("tool_calls") or []] if stream
             else openai_calls(r.json()["choices"][0]["message"]))
    assert [c["function"]["arguments"] for c in calls] == ['{"cmd":"a\\n</parameter>\\nm']


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "run"}}])
def test_a_forced_call_is_held_from_the_first_token(home, qwen, choice):  # noqa: F811
    served = Served(pieces(own(cmd="a")))
    served.chat(tools=[RUN, PING], tool_choice=choice)
    kwargs = served.last[1]
    assert not kwargs.get("grammar_lazy")
    assert Grammar(kwargs["grammar"]).accepts(own("ping")) is (choice == "required")


def test_an_answer_format_beside_the_tools(home, qwen):  # noqa: F811
    served = Served(['{"a": 1}'])
    served.chat(tools=[RUN], response_format={"type": "json_schema", "json_schema": {
        "name": "x", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}})
    g = Grammar(served.last[1]["grammar"])
    assert g.accepts('{"a": 1}') and g.accepts(own(cmd="x")) and not g.accepts("Hello")


def test_tools_switched_off_leave_the_earlier_calls_in_the_form(home, qwen):  # noqa: F811
    served = Served(["ok"])
    call = {"id": "1", "type": "function", "function": {"name": "run", "arguments": '{"cmd": "a"}'}}
    served.client.post("/v1/chat/completions", json={"model": "tool-model", "tools": [RUN], "tool_choice": "none",
        "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [call]},
                     {"role": "tool", "content": "r", "tool_call_id": "1"}, {"role": "user", "content": "y"}]})
    messages, kwargs = served.last
    assert messages[1]["content"] == own(cmd="a") and "grammar" not in kwargs


def test_counting_tokens_reads_the_same_prompt(home, qwen):  # noqa: F811
    served = Served(["ok"])
    served.engine.count_messages_tokens_exact = None
    r = served.client.post("/v1/messages/count_tokens", json={
        "model": "tool-model", "messages": [{"role": "user", "content": "x"}],
        "tools": [{"name": "run", "input_schema": PARAMS}]})
    assert r.status_code == 200, r.text
    counted = served.engine.count_messages_tokens.call_args[0][0]
    assert "<function=FUNCTION_NAME>" in counted[0]["content"]


def test_two_programs_with_other_tools_do_not_mix():
    one, two = request(RUN).reader(), request(PING).reader()
    seen = [[], []]
    for a, b in zip(own(cmd="a").ljust(80), own("ping").ljust(80), strict=True):
        seen[0] += one.feed(a)
        seen[1] += two.feed(b)
    assert [[v.name for k, v in s if k == "call"] for s in seen] == [["run"], ["ping"]]
    assert OPEN_TAG not in str(seen)
