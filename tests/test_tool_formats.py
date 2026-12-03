# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tool-call formats of ``localm.inference.tool_formats``: the json format
gives what the coder gives today, and the qwen3_coder_xml format renders, parses
and constrains calls whose values are raw text."""

from __future__ import annotations

import json
import re
import types

import pytest

from localm.inference import gbnf
from localm.inference import tool_formats as tf
from localm.inference.tool_calling import Tool

Q = tf.QWEN3_CODER_XML
J = tf.JSON

WRITE_SCHEMA = {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}},
    "required": ["path", "content"]}
SCHEMAS = {
    "write_file": WRITE_SCHEMA,
    "read_file": {"type": "object", "properties": {"path": {"type": "string"}},
                  "required": ["path"]},
    "edit_file": {"type": "object", "properties": {
        "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
        "required": ["path", "old", "new"]},
    "tree": {"type": "object", "properties": {
        "path": {"type": "string"}, "max_depth": {"type": "integer"}}},
    "typed": {"type": "object", "properties": {
        "n": {"type": "integer"}, "x": {"type": "number"}, "flag": {"type": "boolean"},
        "items": {"type": "array", "items": {"type": "string"}},
        "obj": {"type": "object"}, "maybe": {"type": ["string", "array"]},
        "text": {"type": "string"}}},
}
NAMES = set(SCHEMAS)


def _write(content: str, path: str = "a.py") -> str:
    return Q.render_call("write_file", {"path": path, "content": content})


#  The seed-2 cut: Qwen3-Coder-30B wrote this file under the lazy JSON grammar,
#  and the grammar closed the content string at the bare quote after "{".
SEED2_PREFIX = (
    "from http.server import BaseHTTPRequestHandler\nimport json\nimport urllib.parse\n\n"
    "class HabitHandler(BaseHTTPRequestHandler):\n    # In-memory storage for habits\n"
    "    habits = [\n        {")
SEED2_CONTENT = SEED2_PREFIX + (
    '"id": 1, "name": "Morning Run", "done": False},\n    ]\n\n'
    "    def do_GET(self):\n        self.send_response(200)\n"
    '        self.send_header("Content-Type", "application/json")\n'
    "        self.end_headers()\n"
    '        self.wfile.write(json.dumps({"habits": self.habits}).encode())\n')

ADVERSARIAL = [
    'say "hi" and {"a": "b"}',
    "C:\\path\\new\\table \\n \\t \\\\",
    "line1\r\nline2\r\n",
    "",
    "ends with a newline\n",
    "\nstarts with a newline",
    "\n\n",
    'a = "</parameter>" + b',
    "x\n</parameter>\nprose after the closing sequence",
    "</tool_call> and </function> inside a line",
    '{"name": "write_file", "args": {"path": "x"}}',
    "'''triple'''\n\"\"\"quoted\"\"\"\n",
    '<root><child a="1"/><parameter=x>y</parameter></root>',
    "<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n</function>\n"
    "</tool_call>\nmore text",
    "h\u00e9llo \u2713 \u4e2d\u6587 \U0001F600",
    SEED2_CONTENT,
]


class TestRoundTrip:
    @pytest.mark.parametrize("value", ADVERSARIAL)
    @pytest.mark.parametrize("strict", [False, True])
    def test_render_then_parse_gives_the_value_back(self, value, strict):
        parsed = tf.parse_native_calls(_write(value), NAMES, SCHEMAS, strict=strict)
        assert not parsed.malformed and not parsed.unfinished
        call = parsed.calls[0]
        assert call.name == "write_file" and call.tagged
        expected = {"path": "a.py", "content": value}
        if not strict and "\n</parameter>\n</function>\n</tool_call>" in value:
            assert call.ambiguous and call.alternative.args == expected
            assert all(c.contingent_on == 0 for c in parsed.calls[1:])
            return
        assert len(parsed.calls) == 1
        assert call.args == expected
        assert not call.ambiguous

    def test_a_value_ending_in_the_whole_call_tail_is_ambiguous_without_the_grammar(self):
        value = 'fixture = """\n</parameter>\n</function>\n</tool_call>\n"""\nprint(1)'
        text = _write(value)
        lenient = tf.parse_native_calls(text, NAMES, SCHEMAS)
        call = lenient.calls[0]
        assert call.ambiguous
        assert call.args["content"] == 'fixture = """'
        assert call.alternative.args == {"path": "a.py", "content": value}
        strict = tf.parse_native_calls(text, NAMES, SCHEMAS, strict=True)
        assert strict.calls[0].args["content"] == value
        assert not strict.calls[0].ambiguous

    def test_a_full_fake_call_inside_a_value_is_one_ambiguous_call_and_a_contingent_one(self):
        fake = ("\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n"
                "<parameter=path>\nsecret.txt\n</parameter>\n</function>\n</tool_call>\n")
        value = "head" + fake + "tail"
        parsed = tf.parse_native_calls(_write(value), NAMES, SCHEMAS)
        first, second = parsed.calls
        assert first.ambiguous and first.alternative.args["content"] == value
        assert second.name == "read_file" and second.contingent_on == 0
        assert second.ambiguous
        kept = tf.apply_choice(parsed.calls, 0, "B")
        assert [c.name for c in kept] == ["write_file"]
        assert kept[0].args["content"] == value and not kept[0].ambiguous
        a = tf.apply_choice(parsed.calls, 0, "A")
        assert [c.name for c in a] == ["write_file", "read_file"]
        assert a[0].args["content"] == "head"

    def test_a_call_before_the_one_cut_short_is_ambiguous_too_and_the_write_is_asked(self):
        value = 'f = """\n</parameter>\n</function>\n</tool_call>\n"""\nend'
        text = Q.render_call("read_file", {"path": "b.py"}) + "\n" + _write(value)
        first, second = tf.parse_native_calls(text, NAMES, SCHEMAS).calls
        assert first.name == "read_file" and first.ambiguous
        assert second.name == "write_file" and second.ambiguous and second.contingent_on == 0
        assert second.alternative.args["content"] == value
        assert not tf.needs_choice(first, {"read_file"})
        assert tf.needs_choice(second, {"read_file"})
        kept = tf.apply_choice(tf.apply_choice([first, second], 0, "A"), 1, "B")
        assert kept[1].args["content"] == value

    def test_choice_b_drops_every_call_inside_its_span(self):
        value = 'f = """\n</parameter>\n</function>\n</tool_call>\n"""\nend'
        tail = "\n</parameter>\n</function>\n</tool_call>\n"
        text = (_write("head" + tail + _write("x") + "\n"
                       + Q.render_call("run_shell", {"command": "echo hi"}) + "\ntrailing")
                + "\n" + _write(value))
        names = NAMES | {"run_shell"}
        calls = tf.parse_native_calls(text, names, SCHEMAS).calls
        assert calls[0].ambiguous
        for i, c in enumerate(calls):
            if c.ambiguous:
                kept = tf.apply_choice(calls, i, "B")
                end = calls[i].alternative.end
                assert all(k.start >= end for k in kept[i + 1:])

    def test_the_seed2_text_that_json_cut_is_parsed_whole(self):
        assert re.search(r'\{"\s*\}\s*\}\s*</tool_call>',
                         '<tool_call>{"name": "write_file", "args": {"path": "server.py", '
                         '"content": "' + json.dumps(SEED2_PREFIX)[1:-1] + '"  }  }  </tool_call>')
        for strict in (False, True):
            call = tf.parse_native_calls(_write(SEED2_CONTENT, "server.py"), NAMES, SCHEMAS,
                                         strict=strict).calls[0]
            assert call.args["content"] == SEED2_CONTENT
            assert '{"id": 1' in call.args["content"]

    def test_two_calls_in_a_row_are_two_calls_and_neither_takes_in_the_other(self):
        text = _write("one") + "\n" + Q.render_call("read_file", {"path": "b.py"})
        for strict in (False, True):
            calls = tf.parse_native_calls(text, NAMES, SCHEMAS, strict=strict).calls
            assert [(c.name, c.args) for c in calls] == [
                ("write_file", {"path": "a.py", "content": "one"}),
                ("read_file", {"path": "b.py"})]
            first, second = calls
            assert not first.open_reading and not second.open_reading
            assert second.contingent_on is None and tf.covered_by(first, calls[1:]) == []

    def test_a_closing_tag_left_behind_lets_the_first_take_in_the_second(self):
        left = "\nrest\n</parameter>\n</function>\n</tool_call>"
        text = _write("one") + "\n" + Q.render_call("read_file", {"path": "b.py"}) + left
        calls = tf.parse_native_calls(text, NAMES, SCHEMAS).calls
        first, second = calls
        assert first.alternative is not None and first.alternative.end == len(text)
        assert first.alternative.args["content"].endswith("\nrest")
        assert second.contingent_on == 0
        assert tf.covered_by(first, calls[1:]) == [second]
        assert tf.needs_choice(first, {"read_file"}, ["read_file"])
        read_first = tf.parse_native_calls(
            Q.render_call("read_file", {"path": "b.py"}) + "\n" + _write("one") + left,
            NAMES, SCHEMAS).calls
        assert tf.needs_choice(read_first[0], {"read_file"}, ["write_file"])
        assert not tf.needs_choice(read_first[0], {"read_file"}, ["read_file"])

    def test_a_param_head_inside_a_value_reads_as_a_param_and_the_tool_refuses_it(self):
        value = "a\n</parameter>\n<parameter=other>\nb"
        call = tf.parse_native_calls(_write(value), NAMES, SCHEMAS).calls[0]
        assert call.args == {"path": "a.py", "content": "a", "other": "b"}

    def test_a_repeated_parameter_name_is_never_a_split(self):
        value = "a\n</parameter>\n<parameter=path>\nb"
        call = tf.parse_native_calls(_write(value), NAMES, SCHEMAS).calls[0]
        assert call.args == {"path": "a.py", "content": value}


class TestUnfinished:
    def test_a_call_cut_inside_its_value_is_unfinished_and_never_returned(self):
        text = _write("x = 1\ny = 2\n")
        cut = text[:text.index("y = 2")]
        for strict in (False, True):
            parsed = tf.parse_native_calls(cut, NAMES, SCHEMAS, strict=strict)
            assert parsed.calls == []
            assert parsed.unfinished == "write_file" and parsed.unfinished_at == 0

    def test_a_wrapped_call_without_its_tool_call_close_never_runs(self):
        text = _write("x")
        cut = text[:-len("</tool_call>")]
        parsed = tf.parse_native_calls(cut, NAMES, SCHEMAS)
        assert parsed.calls == [] and parsed.unfinished == "write_file"

    def test_nothing_inside_an_unfinished_call_is_read_as_a_call(self):
        inner = "<function=read_file>\n<parameter=path>\nx\n</parameter>\n</function>"
        text = _write("print(1)\n" + inner + "\nmore")
        cut = text[:text.index("\nmore")]
        parsed = tf.parse_native_calls(cut, NAMES, SCHEMAS)
        assert parsed.calls == [] and parsed.unfinished == "write_file"

    def test_a_cut_reply_whose_value_holds_a_fake_call_tail_does_not_run_the_short_reading(self):
        value = 'fixture = """\n</parameter>\n</function>\n</tool_call>\n"""\nmore code'
        text = _write(value)
        cut = text[:text.index("more code") + 4]
        parsed = tf.parse_native_calls(cut, NAMES, SCHEMAS, cut=True)
        assert parsed.calls == [] and parsed.unfinished == "write_file"
        strict = tf.parse_native_calls(cut, NAMES, SCHEMAS, strict=True)
        assert strict.calls == [] and strict.unfinished == "write_file"

    def test_a_complete_call_in_a_cut_reply_still_runs(self):
        parsed = tf.parse_native_calls(_write("x") + "\n", NAMES, SCHEMAS, cut=True)
        assert [c.name for c in parsed.calls] == ["write_file"]

    def test_a_bare_call_inside_the_value_of_a_cut_call_never_runs(self):
        names = {"write_file", "run_shell"}
        text = ('<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n'
                '<parameter=content>\ns = "</tool_call>"\n<function=run_shell>\n'
                "<parameter=command>\nrm -rf build\n</parameter>\n</function>\n")
        parsed = tf.parse_native_calls(text, names, SCHEMAS)
        assert parsed.calls == [] and parsed.malformed == [0]
        parsed = tf.parse_native_calls(text, names, SCHEMAS, cut=True)
        assert parsed.calls == [] and parsed.malformed == []
        assert (parsed.unfinished, parsed.unfinished_at) == ("write_file", 0)

    def test_a_write_before_a_malformed_call_is_asked_about(self):
        text = ("<tool_call>\n<function=write_file>\n<parameter=path>\ndoc.md\n</parameter>\n"
                "<parameter=content>\nExample:\n</parameter>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=foo>\nmore text\n</parameter>\n</function>\n</tool_call>\n")
        parsed = tf.parse_native_calls(text, {"write_file"}, SCHEMAS)
        call = parsed.calls[0]
        assert call.args["content"] == "Example:" and call.ambiguous
        assert "<function=foo>" in call.alternative.args["content"]
        assert tf.needs_choice(call, {"read_file"})

    def test_a_call_with_its_close_but_no_valid_split_is_malformed(self):
        text = "<tool_call>\n<function=write_file>\n<parameter=path>\na\n</function>\n</tool_call>"
        parsed = tf.parse_native_calls(text, NAMES, SCHEMAS)
        assert parsed.calls == [] and parsed.malformed == [0]


class TestBounded:
    def test_many_closing_sequences_inside_a_value_parse_quickly(self):
        import time
        value = "x = '</parameter>' \n</parameter>\nnot a call\n" * 5000
        text = _write(value)
        for strict in (False, True):
            started = time.monotonic()
            call = tf.parse_native_calls(text, NAMES, SCHEMAS, strict=strict).calls[0]
            assert time.monotonic() - started < 5.0
            assert call.args["content"] == value

    def test_many_calls_with_closing_tags_after_them_stay_bounded(self):
        import time
        one = Q.render_call("read_file", {"path": "a"}) + "\n</parameter>\n"
        text = one * 300
        started = time.monotonic()
        parsed = tf.parse_native_calls(text, NAMES, SCHEMAS)
        assert time.monotonic() - started < 10.0
        assert len(parsed.calls) >= 1


class TestOpeners:
    def test_a_qwen_reply_in_a_json_session_is_read(self):
        reply = ("I will write it.\n<tool_call>\n<function=write_file>\n<parameter=path>\n"
                 "a.py\n</parameter>\n<parameter=content>\nprint(\"hi\")\n</parameter>\n"
                 "</function>\n</tool_call>")
        assert tf.native_attempt(reply, NAMES)
        call = tf.parse_native_calls(reply, NAMES, SCHEMAS).calls[0]
        assert call.args == {"path": "a.py", "content": 'print("hi")'}

    def test_a_json_call_is_not_a_native_call(self):
        reply = J.example("read_file", {"path": "a.py"})
        assert not tf.native_attempt(reply, NAMES)
        assert tf.parse_native_calls(reply, NAMES, SCHEMAS).calls == []

    def test_a_bare_function_block_of_a_tool_is_a_call(self):
        text = "<function=read_file>\n<parameter=path>\nb.py\n</parameter>\n</function>"
        call = tf.parse_native_calls(text, NAMES, SCHEMAS).calls[0]
        assert call.args == {"path": "b.py"} and not call.tagged

    def test_a_bare_function_block_of_an_unknown_name_is_text(self):
        text = "<function=rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>"
        assert tf.parse_native_calls(text, NAMES, SCHEMAS).calls == []

    def test_a_function_tag_mentioned_in_prose_is_not_an_attempt(self):
        text = "I could use <function=read_file> here, but I will not."
        assert not tf.native_attempt(text, NAMES)
        parsed = tf.parse_native_calls(text, NAMES, SCHEMAS)
        assert parsed.calls == [] and not parsed.unfinished

    def test_strict_reading_starts_at_the_first_wrapped_call(self):
        text = ("<think>maybe <function=read_file>\n<parameter=path>\nx\n</parameter>\n"
                "</function> later</think>\n" + _write("ok"))
        parsed = tf.parse_native_calls(text, NAMES, SCHEMAS, strict=True)
        assert [(c.name, c.args["content"]) for c in parsed.calls] == [("write_file", "ok")]


class TestTypedValues:
    def _args(self, **raw):
        text = "<tool_call>\n<function=typed>\n" + "".join(
            f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in raw.items()
        ) + "</function>\n</tool_call>"
        return tf.parse_native_calls(text, NAMES, SCHEMAS).calls[0].args

    def test_values_take_their_declared_type(self):
        assert self._args(n=" 42 ", x="2.5", flag="True", items='["a", "b"]',
                          obj='{"k": 1}', text="null") == {
            "n": 42, "x": 2.5, "flag": True, "items": ["a", "b"], "obj": {"k": 1},
            "text": "null"}

    def test_a_python_literal_list_is_read(self):
        assert self._args(items="['a', 'b']")["items"] == ["a", "b"]

    def test_a_value_that_fits_no_type_stays_text(self):
        assert self._args(n="forty")["n"] == "forty"
        assert self._args(items="not a list")["items"] == "not a list"

    def test_hostile_nesting_stays_text(self):
        deep = "[" * 200_000
        args = self._args(x=deep, items=deep, obj="{" * 200_000)
        assert args == {"x": deep, "items": deep, "obj": "{" * 200_000}
        assert self._args(items="[" * 30_000 + "]" * 30_000)["items"] == "[" * 30_000 + "]" * 30_000

    def test_null_is_none_for_a_non_string_parameter(self):
        assert self._args(n="null")["n"] is None

    def test_a_string_or_array_parameter_reads_an_array_and_keeps_text(self):
        assert self._args(maybe='["x"]')["maybe"] == ["x"]
        assert self._args(maybe="plain")["maybe"] == "plain"

    def test_without_schemas_every_value_is_text(self):
        call = tf.parse_native_calls(Q.render_call("tree", {"max_depth": 2})).calls[0]
        assert call.args == {"max_depth": "2"}

    def test_render_writes_non_string_values_as_json(self):
        assert "<parameter=items>\n[\"a\"]\n</parameter>" in Q.render_call("typed", {"items": ["a"]})


class TestChoice:
    def _ambiguous(self, tool="write_file"):
        value = 'f = """\n</parameter>\n</function>\n</tool_call>\n"""\nend'
        if tool == "read_file":
            text = Q.render_call("read_file", {"path": value})
        else:
            text = _write(value)
        parsed = tf.parse_native_calls(text, NAMES, SCHEMAS)
        assert parsed.calls[0].ambiguous
        return parsed, value

    def test_a_write_waits_for_a_choice_and_a_read_only_tool_runs_with_a_note(self):
        parsed, _value = self._ambiguous()
        assert tf.needs_choice(parsed.calls[0], {"read_file", "grep"})
        read, _ = self._ambiguous("read_file")
        assert not tf.needs_choice(read.calls[0], {"read_file", "grep"})
        note = tf.ambiguity_note(read.calls[0])
        assert "path" in note and "</parameter>" in note

    def test_the_message_shows_both_readings(self):
        parsed, _value = self._ambiguous()
        msg = tf.choice_message(parsed.calls[0])
        assert "A: content is 7 characters" in msg
        assert "B: content is" in msg and "end" in msg
        assert "exactly A or B" in msg and "Nothing ran" in msg

    def test_choice_b_runs_b(self):
        parsed, value = self._ambiguous()
        chosen = tf.apply_choice(parsed.calls, 0, "B")[0]
        assert chosen.args == {"path": "a.py", "content": value}
        assert chosen.raw == _write(value)

    def test_the_answer_is_read_after_a_think_block(self):
        assert tf.read_choice("<think>B keeps the fixture</think>\nB") == "B"
        assert tf.read_choice(" A\n") == "A"
        assert tf.read_choice("C") is None

    def test_a_rewritten_call_is_a_call_not_a_choice(self):
        rewrite = _write("fixed")
        assert tf.read_choice(rewrite) is None
        assert tf.parse_native_calls(rewrite, NAMES, SCHEMAS, strict=True).calls[0].args == {
            "path": "a.py", "content": "fixed"}

    def test_a_call_left_unsearched_by_the_budget_is_asked_about(self, monkeypatch):
        monkeypatch.setattr(tf, "_MAX_ALTERNATIVE_SEARCHES", 0)
        value = 'f = """\n</parameter>\n</function>\n</tool_call>\n"""\nend'
        parsed = tf.parse_native_calls(_write(value), NAMES, SCHEMAS)
        call = parsed.calls[0]
        assert parsed.exhausted and call.unchecked and not call.ambiguous
        assert tf.needs_choice(call, {"read_file"})
        assert "exactly A" in tf.choice_message(call) and "too short" in tf.ambiguity_note(call)
        assert not tf.apply_choice(parsed.calls, 0, "A")[0].unchecked
        with pytest.raises(ValueError):
            tf.apply_choice(parsed.calls, 0, "B")

    def test_apply_choice_refuses_a_call_that_is_not_ambiguous(self):
        calls = tf.parse_native_calls(_write("x"), NAMES, SCHEMAS).calls
        with pytest.raises(ValueError):
            tf.apply_choice(calls, 0, "B")


class TestEditGroups:
    def test_consecutive_native_edit_file_calls_form_one_group(self):
        reply = "\n".join(Q.render_call("edit_file", {"path": p, "old": "a", "new": 'b"'})
                          for p in ("x.py", "y.py", "z.py"))
        calls = tf.parse_native_calls(reply, NAMES, SCHEMAS, strict=True).calls
        assert [c.args["path"] for c in calls] == ["x.py", "y.py", "z.py"]
        assert tf.atomic_edit_groups(calls) == [[0, 1, 2]]

    def test_each_run_of_edits_next_to_each_other_is_one_group(self):
        calls = [types.SimpleNamespace(name=n) for n in
                 ("edit_file", "edit_file", "read_file", "edit_file", "edit_file", "edit_file")]
        assert tf.atomic_edit_groups(calls) == [[0, 1], [3, 4, 5]]

    def test_a_call_between_two_edits_keeps_them_apart(self):
        for between in ("write_file", "run_shell"):
            calls = [types.SimpleNamespace(name=n) for n in ("edit_file", between, "edit_file")]
            assert tf.atomic_edit_groups(calls) == []

    def test_a_single_edit_is_no_group_and_json_calls_are_not_grouped(self):
        calls = [types.SimpleNamespace(name="edit_file", native=n)
                 for n in (True, False, True, True)]
        assert tf.atomic_edit_groups(calls[:1]) == []
        assert tf.atomic_edit_groups(calls, is_native=lambda c: c.native) == [[2, 3]]
        assert tf.atomic_edit_groups(calls[:3], is_native=lambda c: c.native) == []


class TestHistory:
    def test_a_call_already_in_the_session_format_stays_byte_identical(self):
        native = _write('print("x")')
        text = "Writing it.\n" + native + "\nDone."
        spans = [(text.index(native), text.index(native) + len(native), "write_file",
                  {"path": "a.py", "content": "IGNORED"})]
        assert tf.rerender_calls(text, spans, Q) == text

    def test_a_call_in_the_other_format_is_rendered_in_the_session_format(self):
        jcall = J.render_call("read_file", {"path": "a.py"})
        text = "x " + jcall + " y"
        out = tf.rerender_calls(text, [(2, 2 + len(jcall), "read_file", {"path": "a.py"})], Q)
        assert out == "x " + Q.render_call("read_file", {"path": "a.py"}) + " y"
        back = tf.rerender_calls(out, [(2, 2 + len(Q.render_call("read_file", {"path": "a.py"})),
                                        "read_file", {"path": "a.py"})], J)
        assert back == text

    def test_native_render_follows_the_template_layout(self):
        assert Q.render_call("read_file", {"path": "a.py"}) == (
            "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
            "</function>\n</tool_call>")

    def test_native_shortening_cuts_each_long_value_and_keeps_the_call_readable(self):
        long_old, long_new = "o" * 900, "n" * 700
        text = Q.render_call("edit_file", {"path": "a.py", "old": long_old, "new": long_new})
        short = Q.shorten_args(text, limit=400, keep=120)
        call = tf.parse_native_calls(short, NAMES, SCHEMAS).calls[0]
        assert call.args["path"] == "a.py"
        assert call.args["old"] == "o" * 120 + " ...[900 characters dropped from the context]"
        assert call.args["new"] == "n" * 120 + " ...[700 characters dropped from the context]"

    def test_json_shortening_covers_edit_file_old_and_new(self):
        text = J.example("edit_file", {"path": "a.py", "old": "o" * 500, "new": "n" * 450})
        short = J.shorten_args(text)
        assert '"old": "' + "o" * 120 + " ...[500 characters dropped from the context]" in short
        assert '"new": "' + "n" * 120 + " ...[450 characters dropped from the context]" in short
        assert '"path": "a.py"' in short


class TestJsonFormatIsTodaysCoder:
    def test_prompt_blocks(self):
        from localm.plugins.coder.prompts import _tool_call_block
        for family in ("gemma", "small", "thinking", "default"):
            assert J.prompt_block(family) == _tool_call_block(family)

    def test_catalogue_and_argument_examples(self):
        from localm.plugins.coder.agent import TOOL_REGISTRY
        from localm.plugins.coder.argnorm import bad_args_message
        from localm.plugins.coder.prompts import _example_args, tool_doc_block
        tool = TOOL_REGISTRY["edit_file"]
        args = _example_args("edit_file", tool)
        assert J.catalogue_example("edit_file", args) in tool_doc_block("edit_file", tool)
        msg = bad_args_message("edit_file", tool, {"bogus": 1})
        assert msg is not None and J.example("edit_file", args) in msg

    def test_history_render_matches_the_url_conversion(self):
        from localm.plugins.coder.backends.http import HTTPBackend
        args = {"path": "\u00e9.py", "content": 'a "b"\n'}
        converted = HTTPBackend._tool_calls_to_xml(
            [{"function": {"name": "write_file", "arguments": json.dumps(args)}}])
        assert J.render_call("write_file", args) == converted

    def test_placeholders_match_the_loop_texts(self):
        from pathlib import Path
        loop = (Path(tf.__file__).resolve().parents[1] / "plugins" / "coder" / "agent"
                / "loop.py").read_text(encoding="utf-8")
        assert "self.tool_format.placeholder(filled=True)" in loop
        assert '{"name": "TOOL_NAME"' not in loop
        assert J.placeholder("edit_file") == (
            '<tool_call>\n{"name": "edit_file", "args": {...}}\n</tool_call>')

    def test_lazy_grammar_and_triggers(self):
        assert J.lazy_grammar() == gbnf.TOOL_CALLS_ONLY
        assert J.triggers(["read_file"], reasoning=False) == [gbnf.TOOL_CALL_TRIGGER]

    def test_forced_grammar_equals_the_coder_s(self):
        """The coder's forced grammar before the wiring: the server's schema
        grammar with "arguments" renamed "args" behind an optional reasoning
        block."""
        from localm.inference.tool_calling import ToolChoice, tool_grammar
        from localm.plugins.coder.agent import context as ctx
        from localm.plugins.coder.agent.tooldefs import _build_openai_tool_defs
        tools = [Tool(f["name"], "", f["parameters"])
                 for f in (d["function"] for d in _build_openai_tool_defs())]
        grammar = tool_grammar(tools, ToolChoice(kind="required"))[0]
        grammar = re.sub(r'^(root-body(?:-\d+)?-arguments-kv ::= )"\\"arguments\\""',
                         r'\1"\\"args\\""', grammar, flags=re.MULTILINE)
        root, _, rest = grammar.partition("\n")
        today = (f"root ::= opt-think tc-ws {root.removeprefix('root ::= ')}\n"
                 + gbnf.OPT_THINK_RULES + rest)
        assert J.forced_grammar(tools) == today
        stub = types.SimpleNamespace(disabled_tools=frozenset(), _always_denied=lambda: [],
                                     _force_not=frozenset(), tool_format=J)
        stub._callable_tools = lambda but_not=frozenset(): (
            ctx._ContextMixin._callable_tools(stub, but_not))
        assert ctx._ContextMixin._forced_call_grammar(stub) == today
        assert ctx._OPT_THINK_RULES == gbnf.OPT_THINK_RULES

    def test_progress_matches_the_coder_regexes(self):
        """The coder's progress regexes before the wiring."""
        name_re = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_]+)"')
        target_re = re.compile(r'"(?:path|command|pattern|url|task)"\s*:\s*"([^"\\]{1,48})')
        pending = '<tool_call>\n{"name": "write_file", "args": {"path": "src/a.py", "content": "x'
        name, target = name_re.search(pending), target_re.search(pending)
        assert name is not None and target is not None
        assert J.progress_name(pending) == name.group(1)
        assert J.progress_target(pending) == target.group(1)
        text = pending + '"}}\n</tool_call>' + J.example("run_shell", {"command": "ls"})
        assert J.targets(text) == target_re.findall(text)

    def test_json_shortening_gives_today_s_result_for_today_s_keys(self):
        """The coder's compaction regex before the wiring."""
        long_arg = re.compile(
            r'("(?:content|new_string|old_string|patch|diff|text)"\s*:\s*")((?:[^"\\]|\\.){401,})"')
        text = J.example("write_file", {"path": "a.py", "content": "c" * 1000})
        theirs = long_arg.sub(
            lambda mo: (f'{mo.group(1)}{mo.group(2)[:120]}'
                        f' ...[{len(mo.group(2)):,} characters dropped from '
                        'the context]"'), text)
        assert J.shorten_args(text) == theirs != text


class TestNativeTexts:
    def test_progress_labels(self):
        pending = "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/server.py\n</par"
        assert Q.progress_name(pending) == "write_file"
        assert Q.progress_target(pending) == "src/server.py"
        assert Q.targets(_write("x", "b.py") + Q.render_call("run_shell", {"command": "ls -l"})) \
            == ["b.py", "ls -l"]

    def test_prompt_block_teaches_raw_values_and_the_edit_group(self):
        block = Q.prompt_block("default")
        assert "<function=TOOL_NAME>" in block and "<parameter=PARAM_NAME>" in block
        assert "no escaping inside it" in block and "all of them or none" in block
        assert '{"name"' not in block
        assert Q.prompt_block("small") != block

    def test_examples_and_placeholders_parse_as_calls(self):
        for text in (Q.example("edit_file", {"path": "a", "old": "b", "new": "c"}),
                     Q.placeholder(filled=True), Q.placeholder("read_file")):
            assert Q.owns(text)
            assert len(tf.parse_native_calls(text, strict=True).calls) == 1

    def test_owns_tells_the_formats_apart(self):
        assert Q.owns(_write("x")) and not J.owns(_write("x"))
        assert J.owns(J.render_call("a", {})) and not Q.owns(J.render_call("a", {}))


class TestResolve:
    def test_json_setting_always_wins(self):
        r = tf.resolve_tool_format("json", tf.TOOL_FORMAT_QWEN3_CODER_XML)
        assert (r.name, r.source) == ("json", "override")

    def test_auto_follows_the_template(self):
        r = tf.resolve_tool_format("auto", tf.TOOL_FORMAT_QWEN3_CODER_XML)
        assert (r.name, r.source, r.note) == ("qwen3_coder_xml", "template", "")
        assert tf.resolve_tool_format("auto", None) == tf.ResolvedFormat("json", "unknown")
        assert tf.resolve_tool_format("auto", "json").source == "template"

    def test_an_unknown_setting_is_read_as_auto_and_named(self):
        r = tf.resolve_tool_format("xml", tf.TOOL_FORMAT_QWEN3_CODER_XML)
        assert r.name == "qwen3_coder_xml" and "xml" in r.note

    def test_get_format(self):
        assert tf.get_format("qwen3_coder_xml") is Q
        assert tf.get_format(None) is J and tf.get_format("other") is J


class TestGrammars:
    def _tools(self):
        from localm.plugins.coder.agent.tooldefs import _build_openai_tool_defs
        return [Tool(f["name"], "", f["parameters"])
                for f in (d["function"] for d in _build_openai_tool_defs())]

    def test_static_native_grammars_pass_the_structure_check(self):
        for g in (gbnf.TOOL_CALLS_QWEN_XML, gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK):
            gbnf.check_grammar_structure(g)
            assert '"<parameter=" ident ">\\n" QV-0 QV-END' in g
            assert gbnf.QWEN_VALUE_RULES in g + "\n"
            assert ".*" not in g

    def test_forced_native_grammar_from_the_real_registry(self, capsys):
        tools = self._tools()
        grammar = Q.forced_grammar(tools)
        gbnf.check_grammar_structure(grammar)
        assert grammar != gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK
        for t in tools:
            assert f'"<function={t.name}>\\n"' in grammar
        assert '"<parameter=max_depth>\\n" ' in grammar
        with capsys.disabled():
            print(f"\nforced native grammar: {len(grammar)} bytes for {len(tools)} tools")

    def test_forced_native_grammar_holds_order_and_types(self):
        grammar = Q.forced_grammar([Tool("t", "", {
            "type": "object", "properties": {
                "a": {"type": "string"}, "b": {"type": "integer"}, "c": {"type": "string"}},
            "required": ["a", "b"]})])
        call = next(line for line in grammar.splitlines() if line.startswith("x-call-0 ::="))
        assert "(x-p-0-0 x-p-0-1 | x-p-0-1 x-p-0-0) x-p-0-2?" in call
        b = next(line for line in grammar.splitlines() if line.startswith("x-p-0-1 ::="))
        assert "QV-0" not in b and b.endswith(" QV-END")
        a = next(line for line in grammar.splitlines() if line.startswith("x-p-0-0 ::="))
        assert a.endswith(" QV-0 QV-END")
        assert gbnf.QWEN_VALUE_RULES in grammar

    def test_many_required_parameters_take_any_order(self):
        props = {k: {"type": "string"} for k in "abcd"}
        grammar = Q.forced_grammar([Tool("t", "", {"type": "object", "properties": props,
                                                   "required": list("abcd")})])
        call = next(line for line in grammar.splitlines() if line.startswith("x-call-0 ::="))
        assert "(x-p-0-0 | x-p-0-1 | x-p-0-2 | x-p-0-3)+" in call

    def test_no_usable_tool_falls_back_to_the_static_grammar(self):
        assert Q.forced_grammar([]) == gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK
        assert Q.forced_grammar([Tool("bad name", "", {})]) == gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK

    def test_choice_grammars_pass_the_structure_check(self):
        tools = self._tools()
        for fmt in (J, Q):
            g = fmt.choice_grammar(tools)
            gbnf.check_grammar_structure(g)
            assert g.startswith('root ::= opt-think choice-ws ("A" | "B") choice-ws | ')
        assert J.choice_grammar([]).startswith('root ::= opt-think choice-ws ("A" | "B")')
        assert Q.choice_grammar(tools, with_b=False).startswith(
            'root ::= opt-think choice-ws "A" choice-ws | ')

    def test_triggers(self):
        assert Q.triggers(["read_file"]) == [gbnf.TOOL_CALL_TRIGGER]
        assert Q.triggers(["read_file"], reasoning=True) == [gbnf.TOOL_CALL_TRIGGER]
        trig = Q.triggers(["read_file", "a.b"], reasoning=False)
        assert trig == [gbnf.TOOL_CALL_TRIGGER, r"(<function=(?:a\.b|read_file)>[\s\S]*)"]
        assert re.fullmatch(trig[1], "<function=read_file>\nrest")
        assert not re.fullmatch(trig[1], "<function=read_filex>")
        assert gbnf._static_shape_rejection(trig[1]) is None

    def test_the_opener_trigger_of_the_real_tool_set_fits(self):
        names = [t.name for t in self._tools()]
        trig = gbnf.native_opener_trigger(names)
        assert trig is not None and len(trig) <= gbnf.MAX_TRIGGER_PATTERN_BYTES
        assert gbnf.native_opener_trigger(["x" * 64] * 1 + [f"t{i:060d}" for i in range(80)]) is None
        assert gbnf.native_opener_trigger(["bad name"]) is None


class TestThinkExitMarker:
    def test_both_formats_split_a_call_started_inside_think(self):
        from localm.textnorm import split_think
        for fmt, call in ((J, J.example("read_file", {"path": "a"})),
                          (Q, Q.render_call("read_file", {"path": "a"}))):
            marker = gbnf.think_exit_marker(True, fmt.triggers(["read_file"]))
            assert marker == fmt.think_marker == "<tool_call>"
            answer, reasoning = split_think("<think>let me look " + call, exit_marker=marker)
            assert call in answer and "let me look" in reasoning

    def test_the_opener_trigger_alone_marks_function(self):
        trig = gbnf.native_opener_trigger(["read_file"])
        assert gbnf.think_exit_marker(True, [trig]) == "<function="
        assert gbnf.think_exit_marker(False, [trig]) is None
        assert gbnf.think_exit_marker(True, ["(other[\\s\\S]*)"]) is None
