# SPDX-License-Identifier: AGPL-3.0-or-later
"""The API asks a Gemma 4 model for calls in the form its template teaches, holds the
reply to it and reads it, whole and in pieces."""

from __future__ import annotations

import json
import random

import pytest

from localm.inference import gbnf, gemma_call, gemma_form
from localm.inference import tool_request as tr
from localm.inference.gemma_form import GemmaCallStream
from localm.inference.tool_calling import ToolChoice, validate_tools
from localm.inference.tool_request import GemmaToolRequest, ToolRequest, tool_request
from tests._gbnf_matcher import Grammar
from tests.test_broken_tool_calls import ask, openai_calls
from tests.test_chat_tools import Served, deltas, finish_of, home, pieces  # noqa: F401
from tests.test_tool_format_grammar_real import check  # noqa: F401

GEMMA = "gemma4"
NODE = {"type": ["object", "null"], "required": ["v"], "properties": {
    "v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}}}
PARAMS = {"type": "object", "required": ["cmd", "wait"], "$defs": {"node": NODE}, "properties": {
    "cmd": {"type": "string"},
    "wait": {"type": "integer"},
    "mode": {"enum": ["fast", "slow", 3, None]},
    "tags": {"type": "array", "items": {"type": "string"}},
    "rate": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    "day": {"type": "string", "format": "date"},
    "node": {"$ref": "#/$defs/node"},
    "Content-Type": {"type": "string"},
    "two words": {"type": "boolean"}}}
RUN = {"type": "function", "function": {"name": "run", "description": "Runs it", "parameters": PARAMS}}
PING = {"type": "function", "function": {"name": "ping"}}
CODE = 'python3 -c "\nprint(\'a\', "<div>", {1: "}"}, \\"x\\")\n"'
FULL = {"cmd": CODE, "wait": -5, "mode": None, "tags": ["a", "b,}"], "rate": 1.5, "day": "2026-12-30",
        "node": {"v": 1, "kids": [{"v": 2, "kids": []}, None]}, "Content-Type": "x", "two words": True}


def own(name="run", **args):
    return gemma_call.render_call(name, args)


def request(*tools, kind="auto", name=None, parallel=True) -> ToolRequest:
    return tool_request(validate_tools(list(tools or (RUN, PING))), ToolChoice(kind, name),
                        parallel, tool_format=GEMMA)


def grammar(*tools, **extra) -> Grammar:
    return Grammar(request(*tools, **extra).grammar()[0])


def read(text, step=None, cut=False, names=("run", "ping")):
    stream = GemmaCallStream(set(names))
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
def gemma(monkeypatch):
    monkeypatch.setattr(tr, "engine_tool_format", lambda engine: (GEMMA, True))


# ------------------------------------------------------------------ reading


WHOLE = {
    "every kind of value": ("Hi. " + own(**FULL), ["Hi. ", ("run", FULL)]),
    "two calls": (own("ping") + "\n" + own(cmd="a", wait=1), [("ping", {}), ("run", {"cmd": "a", "wait": 1})]),
    "no closing token": ("<|tool_call>call:ping{}", [("ping", {})]),
    "the closing tag of the JSON form": ("<|tool_call>call:ping{}</tool_call>", [("ping", {})]),
    "text after it": (own("ping") + "\nDone.", [("ping", {}), "Done."]),
    "a call in JSON": ('<tool_call>\n{"name": "ping", "arguments": {}}\n</tool_call>', [("ping", {})]),
    "white space and a text in quotes": ('<|tool_call> call:run { "cmd" : "a\\n\\"b" , wait: 2 } <tool_call|>',
                                         [("run", {"cmd": 'a\n"b', "wait": 2})]),
    "a bare word": ("<|tool_call>call:run{cmd:ls}<tool_call|>", [("run", {"cmd": "ls"})]),
    "a number JSON cannot carry": ("<|tool_call>call:run{wait:1e999}<tool_call|>", [("run", {"wait": "1e999"})]),
    "a function not offered": (own("nope", a=1) + " x", [own("nope", a=1) + " x"]),
    "a block that holds no call": ("<|tool_call>hm<tool_call|> x", ["<|tool_call>hm<tool_call|> x"]),
    "an opening at the end": ("See <|tool_ca", ["See <|tool_ca"]),
}
BROKEN = {
    "cut in a text": ('<|tool_call>call:run{wait:5,cmd:<|"|>x "y', '{"wait":5,"cmd":"x \\"y'),
    "cut in the token that ends a text": ('<|tool_call>call:run{cmd:<|"|>a<|"', '{"cmd":"a<|\\"'),
    "cut in a number": ("<|tool_call>call:run{wait:5", '{"wait":5'),
    "cut after a comma": ("<|tool_call>call:run{wait:5,", '{"wait":5,'),
    "a value of two words": ("<|tool_call>call:run{cmd:ls -la}<tool_call|>", '{"cmd":"ls"'),
    "a key twice": ("<|tool_call>call:run{wait:1,wait:2}<tool_call|>", '{"wait":1,'),
    "a comma before the end": ("<|tool_call>call:run{wait:1,}<tool_call|>", '{"wait":1,'),
    "a text that goes on after its end": ('<|tool_call>call:run{cmd:<|"|>a<|"|>b<|"|>}<tool_call|>', '{"cmd":"a"'),
}


@pytest.mark.parametrize("step", [None, 1, 3, 7])
@pytest.mark.parametrize("case", WHOLE)
def test_a_call_is_read(case, step):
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
    stream = GemmaCallStream({"run"})
    [(_kind, first)] = stream.feed(BROKEN[case][0]) + stream.finish()
    assert read(first.block()) == [("run", first.raw)]


def test_any_text_reads_the_same_in_pieces():
    rng = random.Random(7)
    parts = ["<|tool_call>", "call:run", "call:no", "{", "}", "a:", "b:", '<|"|>', "x", "1", ",", "[", "]",
             "<tool_call|>", " ", "\n", '"', "\\", "<", "|", "</tool_call>", "<tool_call>",
             '{"name":"run","arguments":{"a":1}}', "true", "-"]
    calls = 0
    for _ in range(4000):
        text = "".join(rng.choice(parts) for _ in range(rng.randrange(1, 16)))
        if rng.random() < 0.5:
            text = "<|tool_call>call:run{a:" + text
        whole = read(text)
        assert read(text, 1) == whole == read(text, rng.randrange(2, 9)), text
        calls += sum(isinstance(e, tuple) for e in whole)
    assert calls > 1000


@pytest.mark.parametrize("text", ['<|"|>' * 3001, "[" * 3000, " " * 3000, "a" * 5000, "9" * 5000])
def test_long_runs_do_not_break_the_reader(text):
    whole = read("<|tool_call>call:run{cmd:" + text)
    assert whole == read("<|tool_call>call:run{cmd:" + text, 5)
    assert [name for name, _arguments in whole] == ["run"]


def test_a_long_bare_word_is_read_once(monkeypatch):
    taken = []

    class Counted:
        def match(self, text, at):
            found = word.match(text, at)
            taken.append(found.end() - at if found else 0)
            return found
    word = gemma_form._WORD_RE
    monkeypatch.setattr(gemma_form, "_WORD_RE", Counted())
    [(_name, raw)] = read("<|tool_call>call:run{cmd:" + "ab" * 3000, 10)
    assert raw == '{"cmd":"' + "ab" * 3000 and sum(taken) < 3 * len(raw)


def test_a_call_that_starts_while_the_model_thinks_is_a_call(home, gemma):  # noqa: F811
    reply = "<think>\nI look. " + own("ping")
    r = Served(pieces(reply)).chat(tools=[PING], stream=True)
    assert [c["function"]["name"] for d in deltas(r) for c in d.get("tool_calls") or []] == ["ping"]
    assert finish_of(r) == "tool_calls"
    body = Served(pieces(reply)).chat(tools=[PING]).json()["choices"][0]
    assert openai_calls(body["message"]) == [("ping", "{}")]


# ------------------------------------------------------------------ grammar


@pytest.mark.parametrize("args", [
    FULL, {"wait": 3, "cmd": "x"}, {"cmd": "", "wait": 0, "mode": "fast"}, {"cmd": "<|x|> < <|", "wait": 1, "mode": 3},
    {"cmd": "a", "wait": 1, "rate": None, "node": None}])
def test_the_grammar_takes_what_the_schema_allows(args):
    assert grammar().accepts(own(**args))


@pytest.mark.parametrize("args", [
    {"cmd": "x"}, {"wait": 3}, {}, {"cmd": "x", "wait": "3"}, {"cmd": "x", "wait": 3, "mode": "other"},
    {"cmd": "x", "wait": 3, "more": 1}, {"cmd": "x", "wait": 3, "day": "soon"}, {"cmd": "x", "wait": 3, "tags": [1]},
    {"cmd": "x", "wait": 10 ** 19}, {"cmd": "x", "wait": 1.5}, {"cmd": "x", "wait": 3, "node": {"kids": []}}, {"cmd": "x", "wait": 3, "node": {"v": 1, "kids": [2]}}])
def test_the_grammar_holds_names_types_and_required_values(args):
    assert not grammar().accepts(own(**args))


@pytest.mark.parametrize("number, taken", [
    ("0", True), ("-0.5", True), ("12e-3", True), ("007", False), ("1e999", False), ("1.", False), ("-", False)])
def test_the_grammar_writes_only_numbers_json_can_carry(number, taken):
    text = "<|tool_call>call:run{rate:" + number + "}<tool_call|>"
    tool = {"type": "function", "function": {"name": "run", "parameters": {
        "type": "object", "properties": {"rate": {"type": "number"}}}}}
    assert grammar(tool).accepts(text) is taken
    assert not taken or isinstance(read(text)[0][1]["rate"], (int, float))


def test_the_order_of_the_schema_or_of_the_alphabet():
    schema = {"type": "object", "required": ["c", "a"], "properties": {k: {"type": "integer"} for k in "cab"}}
    g = grammar({"type": "function", "function": {"name": "run", "parameters": schema}})

    def call(keys):
        return "<|tool_call>call:run{" + ",".join(f"{k}:1" for k in keys) + "}<tool_call|>"
    assert [k for k in ("ca", "cab", "ac", "abc", "cba", "a", "b", "", "caa") if g.accepts(call(k))] == [
        "ca", "cab", "ac", "abc"]


def test_parameters_the_schema_does_not_name():
    def takes(schema, **args):
        return grammar({"type": "function", "function": {"name": "run", "parameters": schema}}).accepts(own(**args))
    named = {"type": "object", "properties": {"a": {"type": "integer"}}}
    assert takes({}, x=1, y="z") and takes({"type": "object"}, x=[1]) and takes({}, )
    assert not takes(named, b=1) and takes(named | {"additionalProperties": {"type": "integer"}}, a=1, b=1, c=2)
    assert not takes(named | {"additionalProperties": {"type": "integer"}}, b="x")
    assert not takes({"type": "object", "properties": {}, "additionalProperties": False}, a=1)


def test_one_call_only_when_asked_and_no_text_after_a_call():
    twice = own("ping") + "\n" + own("ping")
    assert grammar().accepts(twice) and not grammar(parallel=False).accepts(twice)
    assert grammar(parallel=False).accepts(own("ping")) and not grammar().accepts(own("ping") + " Done.")
    assert not grammar().accepts(own("nope"))


@pytest.mark.parametrize("schema", [
    {"$ref": "#"}, {"type": "object", "properties": {"a": {"$ref": "#/x"}}},
    {"type": "object", "properties": {"a": {"$ref": "#"}, "b": {"type": ["array", "object"], "items": {"$ref": "#"}}}},
    {"type": "object", "properties": {"a": {"enum": []}, "b": {"format": ["x"], "type": "string"}, "c": True}},
    {"type": "object", "properties": {"a": {"allOf": [{"type": "string"}]}, "b": {"type": []}}},
    {"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/a"}] * 60}}, "type": "object",
     "properties": {"x": {"$ref": "#/$defs/a"}}}])
def test_a_hostile_schema_still_gives_a_grammar(schema):
    text = request({"type": "function", "function": {"name": "run", "parameters": schema}}).grammar()[0]
    gbnf.check_grammar_structure(text)
    assert text.startswith("root ::= ")
    heads = {line.split(" ::= ")[0]: {part.strip("( ").split(" ")[0] for part in line.split(" ::= ")[1].split(" | ")}
             for line in text.splitlines() if line.startswith("gx-")}
    for name in heads:
        seen, todo = set(), [name]
        while todo:
            todo += [h for h in heads.get(todo.pop(), ()) if h in heads and h not in seen and not seen.add(h)]
        assert name not in seen, f"{name} begins with itself"


def test_a_choice_that_leads_back_to_itself_keeps_its_other_values():
    schema = {"type": "object", "properties": {"a": {"$ref": "#/$defs/a"}}, "$defs": {
        "a": {"anyOf": [{"$ref": "#/$defs/b"}, {"type": "integer"}]},
        "b": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "string"}]}}}
    g = grammar({"type": "function", "function": {"name": "run", "parameters": schema}})
    assert g.accepts(own(a=1)) and g.accepts(own(a="x"))


def test_a_deep_schema_leaves_the_arguments_free(caplog):
    schema: dict = {"type": "integer"}
    for _ in range(60):
        schema = {"type": "object", "properties": {"a": schema}}
    tool = {"type": "function", "function": {"name": "run", "parameters": schema}}
    assert grammar(tool).accepts(own(b="x"))


def test_the_real_engine_takes_the_grammar(check):  # noqa: F811
    text, lazy, triggers = request().grammar()
    assert lazy
    good = [own(**FULL), own("ping") + "\n" + own("ping"), own(wait=1, cmd="<|x|> <")]
    got = check([(text, t) for t in good] + [(text, own(cmd="a")), (text, own(cmd="a", wait="b")),
                                             (text, "I look. " + own("ping"), triggers)])
    assert all(r["valid"] for r in got), got
    assert all(r["accepted"] and r["can_end"] for r in (*got[:3], got[5])), got
    assert not got[3]["accepted"] and not got[4]["accepted"], got


# ------------------------------------------------------------------ prompt and routes


def test_which_form_a_model_gets():
    def named(key):
        return {"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {key: {"type": "string"}}}}}
    assert isinstance(request(), GemmaToolRequest) and isinstance(request(named("$filter")), GemmaToolRequest)
    assert type(request(named('a<|"|>b'))) is ToolRequest
    assert type(request({"type": "function", "function": {"name": "f", "parameters": {
        "anyOf": [{"type": "object"}]}}})) is ToolRequest


@pytest.mark.parametrize("arguments, text", [
    ('{"cmd": "a\\n\\"b\\"", "wait": 5}', own(cmd='a\n"b"', wait=5)),
    ("", own()),
    ('{"cmd": "a<|\\"|>b"}', '<tool_call>\n{"name": "run", "arguments": {"cmd": "a<|\\"|>b"}}\n</tool_call>'),
    ('{"cmd": "a', '<tool_call>\n{"name": "run", "arguments": {"cmd": "a}\n</tool_call>')])
def test_an_earlier_call_is_written_in_the_form_when_it_carries_it(arguments, text):
    call = {"id": "1", "type": "function", "function": {"name": "run", "arguments": arguments}}
    out = request().render([{"role": "assistant", "content": None, "tool_calls": [call]},
                            {"role": "tool", "content": "ok", "tool_call_id": "1"}])
    assert "<|tool_call>call:FUNCTION_NAME{" in out[0]["content"] and '"name": "run"' in out[0]["content"]
    assert out[1]["content"] == text


def test_chat_returns_the_call(home, gemma):  # noqa: F811
    served = Served(pieces("Let me see. " + own(cmd=CODE, wait=5)))
    body = served.chat(tools=[RUN, PING]).json()["choices"][0]
    [(name, arguments)] = openai_calls(body["message"])
    assert name == "run" and json.loads(arguments) == {"cmd": CODE, "wait": 5}
    assert body["message"]["content"] == "Let me see. " and body["finish_reason"] == "tool_calls"
    kwargs = served.last[1]
    assert kwargs["grammar_lazy"] and kwargs["grammar_triggers"] == [gbnf.GEMMA_CALL_TRIGGER]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("route", ["responses", "messages", "ollama"])
def test_every_other_route_carries_the_call(home, gemma, route, stream):  # noqa: F811
    served = Served(pieces(own(cmd="ls -la", wait=5)))
    r = ask(served, route, stream, RUN)
    assert r.status_code == 200, r.text
    assert "ls -la" in r.text and "tool_call|>" not in r.text and "not passed on" not in r.text
    assert "<|tool_call>call:FUNCTION_NAME{" in served.last[0][0]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_broken_call_reaches_the_program_unfinished(home, gemma, stream):  # noqa: F811
    r = Served(pieces("<|tool_call>call:run{cmd:ls -la}<tool_call|>")).chat(tools=[RUN], stream=stream)
    calls = [c for d in (deltas(r) if stream else [r.json()["choices"][0]["message"]])
             for c in d.get("tool_calls") or []]
    assert [c["function"]["arguments"] for c in calls] == ['{"cmd":"ls"']


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_cut_by_the_token_limit_is_told_as_cut(home, gemma, stream):  # noqa: F811
    r = Served(pieces('<|tool_call>call:run{wait:5,cmd:<|"|>ls'), finish="length").chat(tools=[RUN], stream=stream)
    choices = [d for d in deltas(r)] if stream else [r.json()["choices"][0]["message"]]
    calls = [c for d in choices for c in d.get("tool_calls") or []]
    assert [c["function"]["arguments"] for c in calls] == ['{"wait":5,"cmd":"ls']
    assert (finish_of(r) if stream else r.json()["choices"][0]["finish_reason"]) == "length"


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "run"}}])
def test_a_forced_call_is_held_from_the_first_token(home, gemma, choice):  # noqa: F811
    served = Served(pieces(own(cmd="a", wait=1)))
    served.chat(tools=[RUN, PING], tool_choice=choice)
    kwargs = served.last[1]
    assert not kwargs.get("grammar_lazy")
    assert Grammar(kwargs["grammar"]).accepts(own("ping")) is (choice == "required")


def test_an_answer_format_beside_the_tools(home, gemma):  # noqa: F811
    served = Served(['{"a": 1}'])
    served.chat(tools=[RUN], response_format={"type": "json_schema", "json_schema": {
        "name": "x", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}})
    g = Grammar(served.last[1]["grammar"])
    assert g.accepts('{"a": 1}') and g.accepts(own(cmd="x", wait=1)) and not g.accepts("Hello")
