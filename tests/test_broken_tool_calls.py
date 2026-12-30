# SPDX-License-Identifier: AGPL-3.0-or-later
"""A tool call the model breaks or leaves unfinished: the grammar lets it go on, the
reply ends there, and the program gets the call as far as it was written, or an
error where its protocol carries whole arguments only. Also the calls that repeat,
and the length of a reply with tools."""

from __future__ import annotations

import json

import pytest

from localm.inference import http_server
from localm.inference.json_schema_grammar import schema_to_grammar
from localm.inference.tool_calling import (
    CLOSE_TAG, OPEN_TAG, RUN as RUN_LENGTH, RunWatch, ToolCallStream, ToolChoice, render_messages,
    tool_grammar, validate_tools,
)
from tests._gbnf_matcher import Grammar
from tests.test_chat_tools import Served, deltas, finish_of, home, pieces, sse  # noqa: F401

PARAMS = {"type": "object", "required": ["cmd"], "properties": {
    "cmd": {"type": "string"}, "workdir": {"type": "string", "minLength": 1},
    "n": {"type": "integer"}, "l": {"type": "array", "items": {"type": "string"}},
    "x": {}, "o": {"type": "object"}, "mode": {"enum": ["on", "off"]}}}
RUN = {"type": "function", "function": {"name": "run", "parameters": PARAMS}}
ONE = {"type": "function", "function": {"name": "one", "parameters": {
    "type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}
HEAD = OPEN_TAG + '\n{"name": "run", "arguments": {"cmd": "'
END = '"}}\n' + CLOSE_TAG
REAL = HEAD + 'python3 -c "\n    import csv\n    print(1)\n"'

BROKEN = {
    "code after a quote and a new line": (REAL, '{"cmd": "python3 -c "\n    i'),
    "a blank line after the quote": (HEAD + 'python3 -c "\n\nimport csv', '{"cmd": "python3 -c "\n\ni'),
    "a word after the quote": (HEAD + 'echo "hello"', '{"cmd": "echo "h'),
    "a bracket after the quote": (HEAD + 'print(")")', '{"cmd": "print(")'),
    "a quote after a space": (HEAD + 'echo " "a"', '{"cmd": "echo " "'),
    "a comma that no key follows": (HEAD + 'x.split(",")', '{"cmd": "x.split(",")'),
    "a tag after the quote": (HEAD + '"<div>"', '{"cmd": ""<'),
    "in a list": (HEAD + 'a", "l": ["say "hi"', '{"cmd": "a", "l": ["say "h'),
    "in an untyped value": (HEAD + 'a", "x": {"q": "a"b', '{"cmd": "a", "x": {"q": "a"b'),
    "in an open object": (HEAD + 'a", "o": {"q": ",".join', '{"cmd": "a", "o": {"q": ",".'),
    "in a text with a length": (HEAD + 'a", "workdir": "b"c', '{"cmd": "a", "workdir": "b"c'),
}
WHOLE = {
    "one text": HEAD + "ls" + END,
    "escapes": HEAD + 'python3 -c \\"a\\nb\\" \\u00e9 {} [] , : </tool_call>' + END,
    "every kind": (HEAD + 'a", "workdir": "b", "n": 3, "l": ["x", "y"], "x": {"a": [1, "b"]}, '
                   '"o": {"k": "v", "z": null}, "mode": "on"}}\n' + CLOSE_TAG),
    "two calls": (HEAD + "ls" + END + "\n") * 2,
}


def grammars(tools=(RUN, ONE), kind="auto"):
    tools = validate_tools(list(tools))
    return (Grammar(tool_grammar(tools, ToolChoice(kind))[0]),
            Grammar(tool_grammar(tools, ToolChoice(kind), way_out=True)[0]))


def begins(grammar, text):
    """Whether *grammar* can still end a text that begins with *text*."""
    ends = ('"', '"a"', "x", '"]', "]", '": 1')
    return any(grammar.accepts(text + a + b * "}" + "\n" + CLOSE_TAG)
               for a in ("", *ends) for b in (0, 1, 2, 3, 4))


def read(text, step=None, cut=False, names=("run", "one")):
    stream = ToolCallStream(set(names))
    step = step or max(1, len(text))
    events = [e for i in range(0, len(text), step) for e in stream.feed(text[i:i + step])]
    return events + stream.finish(cut)


# ------------------------------------------------------------------ grammar


@pytest.mark.parametrize("case", BROKEN)
def test_the_way_out_admits_what_the_strict_grammar_refuses(case):
    text, written = BROKEN[case]
    strict, out = grammars()
    upto = text[:text.index(written) + len(written)]
    assert not begins(strict, upto)
    assert begins(out, upto)


@pytest.mark.parametrize("text", [
    '""Orders of the shop', 'a""', 'x = ""', 'a", "l": ["""', 'a", "x": {"q": """', 'a", "o": {"q": "b""'])
def test_a_quote_right_after_the_closing_one_is_refused(text):
    for grammar in grammars():
        assert not begins(grammar, HEAD + text)
    assert grammars()[1].accepts(HEAD + '\\"\\"\\"Orders' + END)


def test_quotes_right_after_each_other_are_still_a_broken_call_for_the_reader():
    [(_, call)] = read(HEAD + '""Orders of the shop')
    assert call.broken and call.arguments_json() == '{"cmd": """'


@pytest.mark.parametrize("case", WHOLE)
def test_whole_calls_fit_both_grammars(case):
    for grammar in grammars():
        assert grammar.accepts(WHOLE[case])


def test_the_way_out_keeps_keys_numbers_and_choices():
    _strict, out = grammars()
    for bad in ('a", "zz": 1', 'a", "zz', 'a", "$x": 1', 'a", " cmd": 1', 'a", "\u00e9": 1', 'a", "-x": 1',
                'a", "\\"q": 1', 'a", "-\\"q": 1', 'a", "n": x', 'a", "mode": "maybe"', 'a", "mode": "on"x'):
        assert not begins(out, HEAD + bad), bad


def test_a_key_that_begins_with_a_mark_still_fits():
    tool = {"type": "function", "function": {"name": "run", "parameters": {
        "type": "object", "properties": {"cmd": {"type": "string"}, "-x": {"type": "string"},
                                         "]y": {"type": "string"}}}}}
    _strict, out = grammars([tool])
    assert out.accepts(HEAD + 'a", "-x": "b", "]y": "c' + END)
    assert begins(out, HEAD + 'x.split(",")') and not begins(out, HEAD + 'a", "-z": 1')


def test_large_tool_sets_keep_their_schemas():
    """A set the strict grammar can just hold is held with the way out asked for too."""
    def tools(length):
        props = {f"p{i}": {"type": "string"} for i in range(8)}
        sets = [{"type": "object", "properties": props}] * 24
        sets.append({"type": "object", "properties": {"q" * length: {"type": "string"}}})
        return validate_tools([{"type": "function", "function": {
            "name": f"tool_{n}", "parameters": s}} for n, s in enumerate(sets)])

    held = []
    for length in range(1600, 2500, 100):
        strict, out = (tool_grammar(tools(length), ToolChoice("auto"), way_out=w)[0]
                       for w in (False, True))
        assert ("p7" in strict) == ("p7" in out), length
        held.append("p7" in strict)
    assert held[0] and not held[-1]


def test_a_tool_with_one_parameter_lets_a_comma_after_the_quote_out():
    _strict, out = grammars([ONE])
    head = HEAD.replace("run", "one")
    assert begins(out, head + 'x.split(",")')
    assert out.accepts(head + "ls" + END)


def test_a_forced_call_has_the_way_out_too():
    strict, out = grammars(kind="required")
    assert begins(out, HEAD + 'echo "hello') and not begins(strict, HEAD + 'echo "hello')


def test_without_way_out_the_compiled_grammar_is_the_same_as_before():
    text = schema_to_grammar(PARAMS)
    assert "out-" not in text and "tail" not in text and "value-o" not in text


# ------------------------------------------------------------------ reading


@pytest.mark.parametrize("step", [None, 1, 3])
@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_call_keeps_its_arguments_as_written(case, step):
    text, written = BROKEN[case]
    [(kind, call)] = read(text + '" and" much more text', step)
    assert kind == "call" and call.broken and call.name == "run"
    assert call.arguments_json().startswith(written) and "much" not in call.arguments_json()
    with pytest.raises(ValueError):
        json.loads(call.arguments_json())


@pytest.mark.parametrize("step", [None, 1, 3])
@pytest.mark.parametrize("case", WHOLE)
def test_whole_calls_are_never_broken(case, step):
    events = read(WHOLE[case], step)
    assert events and all(kind == "call" and not c.broken for kind, c in events)


def test_a_broken_call_reads_back_as_itself():
    [(_, call)] = read(REAL)
    [(_, again)] = read(call.block())
    assert again.broken and again.arguments_json() == call.arguments_json()


@pytest.mark.parametrize(("rest", "written"), [
    ("ls", '{"cmd": "ls'), ('ls"', '{"cmd": "ls"'), ('ls", "n"', '{"cmd": "ls", "n"')])
def test_a_call_that_stays_open_is_broken(rest, written):
    [(kind, call)] = read(HEAD + rest)
    assert kind == "call" and call.broken and call.arguments_json() == written


def test_a_call_without_any_arguments_yet_never_looks_like_an_empty_one():
    [(_, call)] = read(OPEN_TAG + '\n{"name": "run", "argum')
    assert call.broken and call.arguments_json() == "{"


@pytest.mark.parametrize("tail", ['"}', '"}}', '"}\n' + CLOSE_TAG, '"}}}\n' + CLOSE_TAG])
def test_whole_arguments_with_a_brace_too_few_or_too_many_are_a_whole_call(tail):
    [(kind, call)] = read(HEAD + "ls" + tail)
    assert kind == "call" and not call.broken and call.arguments == {"cmd": "ls"}


def test_a_call_cut_before_its_name_is_left_out_only_when_the_limit_cut_it():
    text = "Now. " + OPEN_TAG + '\n{"na'
    assert "".join(v for _, v in read(text)) == text
    assert "".join(v for _, v in read(text, cut=True)) == "Now. "


def test_a_broken_call_of_a_tool_that_was_not_offered_stays_text():
    text = REAL.replace('"run"', '"other"')
    assert "".join(v for _, v in read(text)) == text


@pytest.mark.parametrize("blank", ["\u00a0", "\u3000", "\n\u2003"])
@pytest.mark.parametrize("step", [None, 1])
def test_any_white_space_may_stand_around_a_call(blank, step):
    text = OPEN_TAG + blank + '{"name": "run", "arguments": {"cmd": "ls"}}' + blank + CLOSE_TAG
    [(kind, call)] = read(text, step)
    assert kind == "call" and not call.broken and call.arguments == {"cmd": "ls"}


def test_arguments_as_a_string_are_read_without_the_last_brace():
    [(_, call)] = read(OPEN_TAG + '{"name": "run", "arguments": "{\\"cmd\\": \\"ls\\"}"' + CLOSE_TAG)
    assert not call.broken and call.arguments == {"cmd": "ls"}


@pytest.mark.parametrize("step", [None, 1])
def test_a_placeholder_for_the_arguments_stays_text(step):
    text = f'It is {OPEN_TAG}{{"name": "run", "arguments": {{...}}}}{CLOSE_TAG}. Two parts.'
    assert "".join(v for _, v in read(text, step)) == text


@pytest.mark.parametrize(("text", "names"), [
    (HEAD + 'a"}}\n' + HEAD + 'b"}}' + CLOSE_TAG, ["a", "b"]),
    (HEAD + 'a"}}\n{"name": "run", "arguments": {"cmd": "b"}}' + CLOSE_TAG, ["a", "b"]),
    (HEAD + 'a"}} and some text', ["a"])])
@pytest.mark.parametrize("step", [None, 1])
def test_what_follows_a_call_without_its_closing_tag_is_read(text, names, step):
    events = read(text, step)
    assert [c.arguments["cmd"] for k, c in events if k == "call"] == names
    rest = "".join(v for k, v in events if k == "text")
    assert rest.strip() == ("and some text" if "some text" in text else "")


@pytest.mark.parametrize("body", [
    '{"arguments": {"cmd": "ls"}, "name": "run"}', '{"name": "run", "id": "1", "arguments": {"cmd": "ls"}',
    '{"name": "run", "arguments": {"cmd": "ls"}, "id": "1"'])
def test_the_order_of_the_keys_does_not_matter(body):
    [(kind, call)] = read(OPEN_TAG + body + CLOSE_TAG)
    assert kind == "call" and not call.broken and call.arguments == {"cmd": "ls"}


def test_arguments_of_null_are_none():
    [(_, call)] = read(OPEN_TAG + '{"name": "run", "arguments": null}' + CLOSE_TAG)
    assert not call.broken and call.arguments == {}


def test_an_invalid_value_in_closed_json_is_told_without_the_outer_brace():
    [(_, call)] = read(OPEN_TAG + '{"name": "run", "arguments": {"n": tru}}' + CLOSE_TAG)
    assert call.broken and call.arguments_json() == '{"n": tru}'


def test_a_reply_that_describes_the_form_stays_text():
    text = f'Write {OPEN_TAG}{{"name": "run", ...}}{CLOSE_TAG} to call. More text.'
    assert "".join(v for k, v in read(text)) == text


@pytest.mark.parametrize("step", [1, 7, 255, 256, 257, 5000, 20000])
@pytest.mark.parametrize("lead", ["", "Title:", "x" * 300 + "y", "ab" * 900 + "c"])
def test_a_run_is_full_at_the_same_character_whatever_the_pieces(step, lead):
    def full(text):
        watch = RunWatch()
        for i in range(0, len(text), step):
            at = watch.feed(text[i:i + step])
            if at >= 0:
                return i + at
        return -1

    for unit in ("0", " ", "\\n", "ab-", "0123456789abcdef"):
        text = lead + unit * RUN_LENGTH
        assert full(text) == len(lead) + RUN_LENGTH
        assert full(text[:len(lead) + RUN_LENGTH - 1]) == -1
        assert full(text[:len(lead) + RUN_LENGTH - 1] + "z" + unit * 40) == -1
    assert full(lead + " \n\t  \n" * 1000) == len(lead) + RUN_LENGTH
    assert full(lead + "0123456789abcdefg" * 500) == -1


# ------------------------------------------------------------------ history


def test_a_broken_call_goes_back_to_the_model_as_it_was_written():
    history = [{"role": "assistant", "content": "", "tool_calls": [{
        "id": "1", "type": "function",
        "function": {"name": "run", "arguments": '{"cmd": "python3 -c "\ni'}}]}]
    [message] = render_messages(history, [], ToolChoice("none"))
    assert message["content"] == (
        OPEN_TAG + '\n{"name": "run", "arguments": {"cmd": "python3 -c "\ni}\n' + CLOSE_TAG)


# ------------------------------------------------------------------ the routes


def openai_calls(message):
    return [(c["function"]["name"], c["function"]["arguments"]) for c in message["tool_calls"]]


def test_chat_sends_the_call_as_far_as_written_and_ends_the_reply(home):  # noqa: F811
    served = Served(pieces("On it. " + REAL + "x" * 4000))
    choice = served.chat(tools=[RUN]).json()["choices"][0]
    assert openai_calls(choice["message"]) == [("run", '{"cmd": "python3 -c "\n    i')]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"].strip() == "On it."
    assert served.produced < 40


def test_streamed_chat_does_the_same(home):  # noqa: F811
    served = Served(pieces("On it. " + REAL + "x" * 4000))
    r = served.chat(tools=[RUN], stream=True)
    calls = [c for d in deltas(r) for c in d.get("tool_calls") or []]
    assert openai_calls({"tool_calls": calls}) == [("run", '{"cmd": "python3 -c "\n    i')]
    assert finish_of(r) == "tool_calls"
    assert OPEN_TAG not in "".join(d.get("content") or "" for d in deltas(r))


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_the_limit_cut_keeps_length(home, stream):  # noqa: F811
    r = Served(pieces(HEAD + "print(1)"), finish="length").chat(tools=[RUN], stream=stream)
    if stream:
        message = {"tool_calls": [c for d in deltas(r) for c in d.get("tool_calls") or []]}
        finish = finish_of(r)
    else:
        message, finish = r.json()["choices"][0]["message"], r.json()["choices"][0]["finish_reason"]
    assert openai_calls(message) == [("run", '{"cmd": "print(1)')]
    assert finish == "length"


@pytest.mark.parametrize("choice", ["auto", "required"])
def test_the_request_asks_for_the_grammar_with_the_way_out(home, choice):  # noqa: F811
    served = Served(["ok"])
    served.chat(tools=[RUN], tool_choice=choice)
    assert begins(Grammar(served.last[1]["grammar"]), HEAD + 'echo "hello')


def ask(served, route, stream, tool=RUN):
    fn = tool["function"]
    if route == "responses":
        return served.client.post("/v1/responses", json={
            "model": "tool-model", "input": "go", "stream": stream,
            "tools": [{"type": "function", "name": fn["name"], "parameters": fn["parameters"]}]})
    if route == "messages":
        return served.client.post("/v1/messages", json={
            "model": "tool-model", "max_tokens": 500, "stream": stream,
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"name": fn["name"], "input_schema": fn["parameters"]}]})
    return served.client.post("/api/chat", json={
        "model": "tool-model", "stream": stream, "tools": [tool],
        "messages": [{"role": "user", "content": "go"}]})


@pytest.mark.parametrize("stream", [False, True])
def test_responses_carries_the_unfinished_arguments(home, stream):  # noqa: F811
    r = ask(Served(pieces(REAL)), "responses", stream)
    assert r.status_code == 200, r.text
    final = sse(r)[-1]["response"] if stream else r.json()
    [item] = [i for i in final["output"] if i["type"] == "function_call"]
    assert item["arguments"] == '{"cmd": "python3 -c "\n    i'
    assert final["status"] == "completed"


@pytest.mark.parametrize("route", ["messages", "ollama"])
@pytest.mark.parametrize("stream", [False, True])
def test_a_protocol_with_whole_arguments_gets_an_error_that_names_the_tool(home, route, stream):  # noqa: F811
    r = ask(Served(pieces(REAL)), route, stream)
    assert "'run'" in r.text and "not passed on" in r.text
    assert "tool_use" not in r.text and "tool_calls" not in r.text and OPEN_TAG not in r.text
    assert r.status_code == (200 if stream else 500)


@pytest.mark.parametrize("route", ["messages", "ollama"])
@pytest.mark.parametrize("stream", [False, True])
def test_there_a_call_the_limit_cut_is_left_out(home, route, stream):  # noqa: F811
    r = ask(Served(pieces("Wait. " + HEAD + "print(1)"), finish="length"), route, stream)
    assert r.status_code == 200, r.text
    assert "tool_use" not in r.text and "tool_calls" not in r.text
    assert ("max_tokens" if route == "messages" else '"done_reason":"length"') in r.text.replace(
        '"done_reason": ', '"done_reason":')


@pytest.mark.parametrize("route", ["responses", "messages", "ollama"])
@pytest.mark.parametrize("stream", [False, True])
def test_a_whole_call_passes_every_route(home, route, stream):  # noqa: F811
    r = ask(Served(pieces(HEAD + "ls -la" + END)), route, stream)
    assert r.status_code == 200, r.text
    assert "ls -la" in r.text and "not passed on" not in r.text


# ------------------------------------------------------------------ repeats


def many(n, make=lambda i: "ls"):
    return pieces("\n".join(HEAD + make(i) + END for i in range(n)), 40)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("make", "sent"), [
    (lambda i: "ls", 8), (lambda i: "ab"[i % 2], 15), (lambda i: f"ls {i}", 64)])
def test_repeated_calls_end_the_reply(home, stream, make, sent):  # noqa: F811
    served = Served(many(200, make))
    r = served.chat(tools=[RUN], stream=stream)
    if stream:
        calls = [c for d in deltas(r) for c in d.get("tool_calls") or []]
        finish = finish_of(r)
    else:
        calls = r.json()["choices"][0]["message"]["tool_calls"]
        finish = r.json()["choices"][0]["finish_reason"]
    assert len(calls) == sent and finish == "tool_calls"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("start", "finish", "calls"), [
    ("Hello ", "length", []), (HEAD + "ls" + END, "tool_calls", ['{"cmd":"ls"}']),
    (HEAD + 'ls"}}', "tool_calls", ['{"cmd":"ls"}']), ("<think>so ", "length", []),
    (HEAD, "tool_calls", None)])
@pytest.mark.parametrize("unit", ["0", "\n"])
def test_one_piece_over_and_over_ends_the_reply_wherever_it_is(home, stream, start, finish, calls, unit):  # noqa: F811
    served = Served([start, *[unit * 50] * 2000])
    r = served.chat(tools=[RUN], stream=stream)
    if stream:
        got = [c["function"]["arguments"] for d in deltas(r) for c in d.get("tool_calls") or []]
        assert finish_of(r) == finish
    else:
        choice = r.json()["choices"][0]
        got = [c["function"]["arguments"] for c in choice["message"].get("tool_calls") or []]
        assert choice["finish_reason"] == finish
    if calls is None:
        assert len(got) == 1 and got[0].startswith('{"cmd": "') and len(got[0]) < 5000
    else:
        assert got == calls
    assert served.produced < 120 or stream


@pytest.mark.parametrize(("reply", "limit"), [
    ("Title " + "-" * 4300, False), ("Title " + "-" * 4300, True), (HEAD + "0" * 4300, True),
    (HEAD + "ls" + END + " So: " + "-" * 4300, True), ("Title " + "-" * 4000, False),
    ("Title " + "-" * 4000, True), (HEAD + "0" * 4000, True)])
def test_a_reply_ends_alike_streamed_and_whole(home, reply, limit):  # noqa: F811
    def ask(stream):
        served = Served([reply[i:i + 7] for i in range(0, len(reply), 7)],
                        finish="length" if limit else "stop")
        return served.chat(tools=[RUN], stream=stream)

    whole = ask(False).json()["choices"][0]
    streamed = ask(True)
    assert finish_of(streamed) == whole["finish_reason"]
    assert "".join(d.get("content") or "" for d in deltas(streamed)) == (whole["message"]["content"] or "")
    assert ([c["function"]["arguments"] for d in deltas(streamed) for c in d.get("tool_calls") or []]
            == [c["function"]["arguments"] for c in whole["message"].get("tool_calls") or []])


def test_without_tools_one_piece_over_and_over_is_left_alone(home):  # noqa: F811
    served = Served(["0" * 50] * 200)
    assert len(served.chat().json()["choices"][0]["message"]["content"]) == 10000
    text = "".join(d.get("content") or "" for d in deltas(served.chat(stream=True)))
    assert len(text) == 10000


def test_repeated_calls_stop_a_whole_reply_at_once(home):  # noqa: F811
    served = Served(many(200))
    served.chat(tools=[RUN])
    assert served.produced < 40


def test_a_stop_sequence_before_a_broken_call_still_ends_the_reply(home):  # noqa: F811
    choice = Served(pieces("On it. STOP " + REAL)).chat(tools=[RUN], stop="STOP").json()["choices"][0]
    assert choice["finish_reason"] == "stop" and not choice["message"].get("tool_calls")


def test_one_call_only_and_that_one_broken(home):  # noqa: F811
    choice = Served(pieces(REAL)).chat(tools=[RUN], parallel_tool_calls=False).json()["choices"][0]
    assert len(choice["message"]["tool_calls"]) == 1 and choice["finish_reason"] == "tool_calls"


def test_the_limit_after_a_broken_call_does_not_change_the_reason():
    router = http_server._ReplyRouter(None, {"run"}, {})
    router.feed(REAL)
    assert router.stopped and router.finish_reason("length") == "tool_calls"


def test_calls_under_the_bounds_all_pass(home):  # noqa: F811
    r = Served(many(7)).chat(tools=[RUN])
    assert len(r.json()["choices"][0]["message"]["tool_calls"]) == 7
    assert (http_server._MAX_SAME_CALL, http_server._MAX_CALLS) == (8, 64)


# ------------------------------------------------------------------ the length


def limit_of(served, **extra):
    assert served.chat(**extra).status_code == 200
    return served.last[1].get("max_tokens")


def test_a_request_with_tools_has_no_limit_of_its_own(home):  # noqa: F811
    served = Served(["ok"])
    assert limit_of(served, tools=[RUN]) == 0
    assert limit_of(served, tools=[RUN], max_tokens=50) == 50
    assert limit_of(served, tools=[RUN], tool_choice="none") is None
    assert limit_of(served) is None


def test_a_limit_the_person_set_counts_with_tools(home):  # noqa: F811
    from localm.config import update_config
    served = Served(["ok"])
    update_config(lambda cfg: cfg.update(max_tokens=900))
    assert limit_of(served, tools=[RUN]) is None
    update_config(lambda cfg: cfg.update(max_tokens=4096))
    assert limit_of(served, tools=[RUN]) == 0
    update_config(lambda cfg: cfg.update(max_tokens=0))
    assert limit_of(served, tools=[RUN]) is None


def test_a_model_with_a_fixed_reply_size_keeps_the_setting(home):  # noqa: F811
    served = Served(["ok"])
    served.engine.reply_reserve = 1024
    assert limit_of(served, tools=[RUN]) is None
