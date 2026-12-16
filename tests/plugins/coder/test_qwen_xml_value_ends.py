# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where a qwen3_coder_xml value ends.

A value ends at ``</parameter>``, with or without the newline the template
writes before and after it. A ``</parameter>`` written without one of those
newlines, that the rest of a call follows, always ends the value: the native
grammars never let a value hold it (``gbnf.QWEN_LOOSE_VALUE_ENDS``) and no
reading runs a value across it, so two calls are never read as one. The
template's own ``\\n</parameter>\\n`` may stand in a value (a file may hold it).
A value that holds the head of another call or parameter is asked about before
it runs (``NativeCall.overrun``)."""

from __future__ import annotations

import hashlib
import json
import itertools
import random
import re
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.inference import gbnf
from localm.inference import tool_formats as tf
from localm.inference.tool_calling import Tool
from localm.plugins.coder.agent.context import _ContextMixin
from localm.plugins.coder.parser import parse_tool_calls, unfinished_call
from tests._gbnf_matcher import Grammar

Q = tf.QWEN3_CODER_XML
J = tf.JSON
NAMES = {"run_tests", "run_shell", "read_file", "write_file", "edit_file"}

# The reply of the round-3 dogfood session's turn 21 (Qwen3.5-9B-Q6_K under the
# lazy native grammar), byte for byte: the first value has no newline before
# its </parameter>.
R31_REPLY = (
    "\n\n<tool_call>\n<function=run_tests>\n<parameter=runner>\nunittest</parameter>\n"
    "</function>\n</tool_call>\n<tool_call>\n<function=run_shell>\n<parameter=command>\n"
    "cd tests && python -m unittest discover -v 2>&1\n</parameter>\n<parameter=timeout>\n"
    "60\n</parameter>\n</function>\n</tool_call>")
R31_CALLS = [("run_tests", {"runner": "unittest"}),
             ("run_shell", {"command": "cd tests && python -m unittest discover -v 2>&1",
                            "timeout": "60"})]

# The four spellings of a value end: newline before and after, before only,
# after only, neither.
ENDS = {"both": "\n</parameter>\n", "before": "\n</parameter>", "after": "</parameter>\n",
        "neither": "</parameter>"}


def _nc(call) -> tf.NativeCall:
    assert call.native is not None
    return call.native


def _read(calls) -> list[tuple[str, dict]]:
    return [(c.name, c.args) for c in calls]


def _two_calls(end: str, then: str = "</function>") -> str:
    """Two wrapped calls; the first call's value ends with *end*, and *then*
    (``</function>`` or another parameter) follows it."""
    first = "<tool_call>\n<function=read_file>\n<parameter=path>\na.py" + end
    if then == "</function>":
        first += "</function>\n</tool_call>"
    else:
        first += then + "\nb\n</parameter>\n</function>\n</tool_call>"
    second = "<tool_call>\n<function=write_file>\n<parameter=path>\nw.py\n</parameter>\n" \
             "<parameter=content>\nx = 1\n</parameter>\n</function>\n</tool_call>"
    return first + "\n" + second


#  The reader

class TestTheR31Reply:
    @pytest.mark.parametrize("strict", [True, False])
    def test_it_reads_as_its_two_calls(self, strict):
        calls = parse_tool_calls(R31_REPLY, NAMES, strict=strict)
        assert _read(calls) == R31_CALLS
        assert not any(_nc(c).open_reading for c in calls)

    def test_the_strict_reading_names_the_value_that_ended_loose(self):
        found = tf.parse_native_calls(R31_REPLY, NAMES, strict=True)
        assert [c.loose_ends for c in found.calls] == [("runner",), ()]
        assert "the runner value ended at a </parameter>" in tf.loose_end_note(found.calls[0])
        assert tf.loose_end_note(found.calls[1]) == ""

    def test_the_lenient_reading_names_none(self):
        found = tf.parse_native_calls(R31_REPLY, NAMES)
        assert [c.loose_ends for c in found.calls] == [(), ()]

    def test_with_the_newline_it_reads_the_same(self):
        fixed = R31_REPLY.replace("unittest</parameter>", "unittest\n</parameter>")
        for strict in (True, False):
            calls = parse_tool_calls(fixed, NAMES, strict=strict)
            assert _read(calls) == R31_CALLS
            assert all(_nc(c).loose_ends == () for c in calls)


class TestEveryEndSpelling:
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("shape", sorted(ENDS))
    def test_a_value_ends_at_each_spelling_before_a_close(self, strict, shape):
        calls = parse_tool_calls(_two_calls(ENDS[shape]), NAMES, strict=strict)
        assert _read(calls) == [("read_file", {"path": "a.py"}),
                                ("write_file", {"path": "w.py", "content": "x = 1"})]
        assert not any(_nc(c).open_reading for c in calls)
        loose = ("path",) if strict and shape != "both" else ()
        assert _nc(calls[0]).loose_ends == loose

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("shape", sorted(ENDS))
    def test_a_value_ends_at_each_spelling_before_a_parameter(self, strict, shape):
        calls = parse_tool_calls(_two_calls(ENDS[shape], "<parameter=start>"), NAMES,
                                 strict=strict)
        assert _read(calls) == [("read_file", {"path": "a.py", "start": "b"}),
                                ("write_file", {"path": "w.py", "content": "x = 1"})]

    @pytest.mark.parametrize("strict", [True, False])
    def test_spaces_and_tabs_before_what_follows_still_end_it(self, strict):
        reply = _two_calls("</parameter>\n  \t", "<parameter=start>")
        assert _read(parse_tool_calls(reply, NAMES, strict=strict))[0] == (
            "read_file", {"path": "a.py", "start": "b"})

    @pytest.mark.parametrize("strict", [True, False])
    def test_an_empty_value(self, strict):
        for end in ("</parameter>\n", "\n</parameter>\n"):
            reply = "<tool_call>\n<function=read_file>\n<parameter=path>\n" + end + \
                    "</function>\n</tool_call>"
            assert _read(parse_tool_calls(reply, NAMES, strict=strict)) == [
                ("read_file", {"path": ""})]


class TestALooseEndIsNeverCrossed:
    @pytest.mark.parametrize("strict", [True, False])
    def test_a_loose_end_before_a_close_ends_the_value_though_more_would_read(self, strict):
        value = "a = 1</parameter>\n</function>\nb = 2"
        reply = Q.render_call("write_file", {"path": "w.py", "content": value})
        found = tf.parse_native_calls(reply, NAMES, strict=strict)
        assert found.calls == []
        assert (found.unfinished or found.malformed)

    @pytest.mark.parametrize("strict", [True, False])
    def test_text_after_a_loose_tag_that_does_not_continue_a_call_stays_in_the_value(
            self, strict):
        for value in ('x = "</parameter>" + y', "a</parameter> b", "a</parameter>\nprose",
                      "a</parameter>\n<div>", "a</parameter>\n\nprose"):
            reply = Q.render_call("write_file", {"path": "w.py", "content": value})
            assert _read(parse_tool_calls(reply, NAMES, strict=strict)) == [
                ("write_file", {"path": "w.py", "content": value})], value

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("space", [" \n", "\n\n", "\t\n  \n", "\r\n", "\n \n"])
    def test_white_space_after_a_loose_end_still_ends_it(self, strict, space):
        reply = _two_calls("</parameter>" + space)
        assert _read(parse_tool_calls(reply, NAMES, strict=strict)) == [
            ("read_file", {"path": "a.py"}), ("write_file", {"path": "w.py", "content": "x = 1"})]

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("space", ["\n\n", " \n", "\n \n", "\r\n"])
    def test_a_template_end_with_more_space_after_it_still_ends_it(self, strict, space):
        reply = _two_calls("\n</parameter>" + space)
        assert _read(parse_tool_calls(reply, NAMES, strict=strict)) == [
            ("read_file", {"path": "a.py"}), ("write_file", {"path": "w.py", "content": "x = 1"})]

    def test_an_earlier_call_cut_at_a_loose_end_is_asked_about_too(self):
        write = ("<tool_call>\n<function=write_file>\n<parameter=path>\nw.py\n</parameter>\n"
                 "<parameter=content>\nA</parameter>\n</function>\n</tool_call>\n")
        read = Q.render_call("read_file", {"path": "r.py"})
        calls = parse_tool_calls(write + read + "\nB\n</parameter>\n</function>\n</tool_call>",
                                 NAMES)
        assert _read(calls)[0] == ("write_file", {"path": "w.py", "content": "A"})
        assert _nc(calls[0]).unchecked and tf.needs_choice(_nc(calls[0]), ["read_file"])

    def test_a_closing_tag_left_behind_a_loose_end_is_asked_about(self):
        reply = ("<tool_call>\n<function=write_file>\n<parameter=path>\nfixture.txt\n"
                 "</parameter>\n<parameter=content>\nx</parameter>\n</function>\n</tool_call>\n"
                 "more\n</parameter>\n</function>\n</tool_call>")
        calls = parse_tool_calls(reply, NAMES)
        nc = _nc(calls[0])
        assert nc.args["content"] == "x" and nc.unchecked and nc.open_reading
        assert tf.needs_choice(nc, ["read_file"])
        assert tf.choice_message(nc).startswith(
            "[ambiguous call] Nothing ran. Your write_file call is followed by a closing tag")


class TestTheTemplateEndInAValue:
    FILE = 'fixture = """\n</parameter>\n</function>\n</tool_call>\n"""\nprint(1)\n'

    def test_a_file_holding_the_template_end_is_written_whole_under_strict(self):
        reply = Q.render_call("write_file", {"path": "w.py", "content": self.FILE})
        calls = parse_tool_calls(reply, NAMES, strict=True)
        assert _read(calls) == [("write_file", {"path": "w.py", "content": self.FILE})]
        assert not _nc(calls[0]).open_reading and _nc(calls[0]).loose_ends == ()

    def test_read_leniently_it_is_asked_about_with_the_whole_file_as_b(self):
        reply = Q.render_call("write_file", {"path": "w.py", "content": self.FILE})
        nc = _nc(parse_tool_calls(reply, NAMES)[0])
        assert nc.alternative is not None and not nc.overrun
        assert nc.alternative.args["content"] == self.FILE

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_file_ending_in_the_template_end_and_a_whole_call_is_read_as_two_calls(
            self, strict):
        value = "head = 1\n</parameter>\n</function>\n</tool_call>\n" + Q.render_call(
            "read_file", {"path": "r.py"})[:-len("\n</parameter>\n</function>\n</tool_call>")]
        reply = Q.render_call("write_file", {"path": "w.py", "content": value})
        calls = parse_tool_calls(reply, NAMES, strict=strict)
        assert _read(calls) == [("write_file", {"path": "w.py", "content": "head = 1"}),
                                ("read_file", {"path": "r.py"})]
        assert not any(_nc(c).open_reading for c in calls)


#  A value that holds the head of another call or parameter

class TestOverrun:
    MISSING_CLOSE = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\nw.py\n</parameter>\n"
        "<parameter=content>\nx = 1\n</function>\n</tool_call>\n<tool_call>\n"
        "<function=read_file>\n<parameter=path>\nr.py\n</parameter>\n</function>\n"
        "</tool_call>")

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_missing_close_that_swallows_a_call_is_never_run_silently(self, strict):
        calls = parse_tool_calls(self.MISSING_CLOSE, NAMES, strict=strict)
        assert [c.name for c in calls] == ["write_file"]
        nc = _nc(calls[0])
        assert nc.overrun == "content" and nc.open_reading
        assert tf.needs_choice(nc, ["read_file"])
        msg = tf.choice_message(nc)
        assert msg.startswith("[ambiguous call] Nothing ran. The content value of your "
                              "write_file call holds <function=read_file>, the head of "
                              "another call")
        assert "a call written there does not run" in msg
        assert "Answer with exactly A" in msg and " B" not in msg.split("Answer")[1]
        chosen = tf.apply_choice([nc], 0, "A")[0]
        assert not chosen.open_reading and chosen.overrun == ""
        with pytest.raises(ValueError):
            tf.apply_choice([nc], 0, "B")

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_missing_close_between_parameters_is_never_run_silently(self, strict):
        reply = ("<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n"
                 "<parameter=old>\nx = 1\n<parameter=new>\nx = 2\n</parameter>\n"
                 "</function>\n</tool_call>")
        calls = parse_tool_calls(reply, NAMES, strict=strict)
        assert _nc(calls[0]).overrun == "old"

    def test_a_read_only_overrun_runs_with_a_note(self):
        reply = self.MISSING_CLOSE.replace("write_file", "read_file", 1)
        nc = _nc(parse_tool_calls(reply, NAMES)[0])
        assert not tf.needs_choice(nc, ["read_file"])
        note = tf.ambiguity_note(nc)
        assert note.startswith("[note] The content value of this read_file call holds "
                               "<function=read_file>, the head of another")
        assert "a call written there did NOT run" in note

    @pytest.mark.parametrize("value", [
        'TEMPLATE = "<tool_call>\\n<function=" + name + ">\\n"',
        "{{- '<function=' + tool_call.name + '>\\n' }}",
        "{{- '<parameter=' + args_name + '>\\n' }}",
        "use <function=read_file> to read", "<parameter=path> holds the path",
        "a <function=x> b\n<parameter=y> c",
    ])
    def test_text_about_the_format_is_no_overrun(self, value):
        assert tf.overrun_at(value) == -1
        call = parse_tool_calls(Q.render_call("write_file", {"path": "w", "content": value}),
                                NAMES, strict=True)[0]
        assert call.args["content"] == value and not _nc(call).open_reading

    @pytest.mark.parametrize("value", [
        "<function=read_file>\n<parameter=path>", "<function=read_file></function>",
        "<function=f>  \n  </function>", "x\n<parameter=new>\ny",
        "</function>\n</tool_call>\n<tool_call>\n<function=run_shell>\n\n<parameter=command>ls",
    ])
    def test_the_head_of_a_call_or_parameter_is_one(self, value):
        assert tf.overrun_at(value) >= 0

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_call_swallowed_after_a_blank_line_is_never_run_silently(self, strict):
        reply = ("<tool_call>\n<function=write_file>\n<parameter=path>\nw.py\n</parameter>\n"
                 "<parameter=content>\nx = 1\n</function>\n</tool_call>\n<tool_call>\n"
                 "<function=run_shell>\n\n<parameter=command>ls\n</parameter>\n</function>\n"
                 "</tool_call>")
        calls = parse_tool_calls(reply, NAMES, strict=strict)
        assert [c.name for c in calls] == ["write_file"]
        assert _nc(calls[0]).overrun == "content" and _nc(calls[0]).open_reading

    def test_the_overrun_search_is_linear(self):
        for value in ("<function=f>" + " " * 200_000 + "x",
                      "<function=f>" + "\t" * 100_000 + "\n" + " " * 100_000 + "x",
                      "<parameter=" + "a" * 200_000):
            t0 = time.perf_counter()
            assert tf.overrun_at(value) == -1
            assert time.perf_counter() - t0 < 1.0


#  The grammars

_END_RE = re.compile(r"</parameter>([ \t\r\n]*)(?:<parameter=|</function>)")


def holds_loose_end(text: str) -> bool:
    """Whether *text* holds a </parameter> that a parameter or </function>
    follows past white space, spelt other than as the template writes it."""
    for m in _END_RE.finditer(text):
        before = m.start() > 0 and text[m.start() - 1] == "\n"
        if not (before and re.fullmatch(r"\n[ \t]*", m.group(1))):
            return True
    return False
PIECES = ["</parameter>", "<parameter=", "</function>", "<function=", "\n", " ", "\t",
          "<", "/", ">", "=", "p", "x", "</", "parameter", "function", "\r", "é"]


def _value_grammar() -> Grammar:
    return Grammar("root ::= QV-0\n" + gbnf.QWEN_VALUE_RULES)


def _accepts(grammar: str, text: str) -> bool:
    """``Grammar(grammar).accepts(text)`` on a thread with a deep stack: the
    matcher recurses once per character of a value. The process-wide
    recursion limit and thread stack size are restored before it returns."""
    out: list = []
    old_stack = threading.stack_size(192 * 1024 * 1024)
    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(200_000)
        worker = threading.Thread(target=lambda: out.append(Grammar(grammar).accepts(text)))
        worker.start()
        worker.join()
    finally:
        sys.setrecursionlimit(old_limit)
        threading.stack_size(old_stack)
    assert out, "the matcher failed"
    return out[0]


def test_the_matcher_helper_leaves_the_recursion_limit_as_it_was():
    before = sys.getrecursionlimit()
    assert _accepts(gbnf.TOOL_CALLS_QWEN_XML, Q.render_call("read_file", {"path": "a"}))
    assert sys.getrecursionlimit() == before


class TestTheValueRule:
    def test_it_refuses_exactly_the_loose_ends(self):
        grammar = _value_grammar()
        rng = random.Random(20261203)
        seen = {True: 0, False: 0}
        for _ in range(6000):
            value = "".join(rng.choice(PIECES) for _ in range(rng.randint(0, 9)))
            holds = holds_loose_end("\n" + value)
            assert grammar.accepts(value) is not holds, repr(value)
            seen[holds] += 1
        assert seen[True] > 100 and seen[False] > 1000

    @pytest.mark.parametrize("value", [
        "unittest</parameter>\n</function>", "a</parameter><parameter=b", "a</parameter> \t</function>",
        "\n</parameter></function>", "\n</parameter>  <parameter=x>", "x</parameter>\n  <parameter=",
        "x</parameter> \n</function>", "x</parameter>\n\n</function>", "\n</parameter>\n\n</function>",
        "\n</parameter> \n<parameter=", "\n</parameter>\r\n</function>",
    ])
    def test_a_loose_end_that_a_call_follows_is_refused(self, value):
        assert not _value_grammar().accepts(value)

    @pytest.mark.parametrize("value", [
        "", "\n</parameter>\n</function>", "a\n</parameter>\n<parameter=b>", "</parameter>\n</function>",
        'x = "</parameter>"', "a</parameter> b", "</div>\n<p>", "<function=f>\n<parameter=x>",
        "a</parameter>\n\nprose", "\n</parameter>\n   \t</function>", "</tool_call>\n<tool_call>",
        "a <| b |> c",
    ])
    def test_other_text_stays_writable(self, value):
        assert _value_grammar().accepts(value)


class TestJsonStringsInTypedValues:
    """A typed value is JSON; its strings never spell </parameter> in the
    forced grammar, so no typed value holds a loose value end."""

    def _grammar(self) -> Grammar:
        return Grammar("root ::= string\n" + gbnf.literal_free_string_rules("</parameter>"))

    def test_the_string_rule_refuses_exactly_the_text(self):
        grammar = self._grammar()
        rng = random.Random(3371)
        pieces = ["</parameter>", "</parameter", "<", "/", "p", "a", ">", "x", " ", "\\n",
                  '\\"', "\\u003c", "é", "</", "<<"]
        seen = {True: 0, False: 0}
        for _ in range(3000):
            body = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 6)))
            holds = "</parameter>" in body
            assert grammar.accepts('"' + body + '"') is not holds, repr(body)
            seen[holds] += 1
        assert seen[True] > 300 and seen[False] > 300
        assert not grammar.accepts('"a"b"') and not grammar.accepts('"a\nb"')

    @pytest.mark.parametrize("which", ["forced", "choice"])
    def test_a_typed_value_cannot_hold_the_closing_tag(self, which):
        grammar = GRAMMARS[which]()
        head = "<tool_call>\n<function=set_todos>\n<parameter=items>\n"
        tail = "\n</parameter>\n</function>\n</tool_call>"
        assert not _accepts(grammar, head + '["a</parameter></function>b"]' + tail)
        assert _accepts(grammar, head + '["a\\u003c/parameter></function>b"]' + tail)

    def test_the_escaped_text_reads_back_whole(self):
        schemas = {t.name: t.parameters for t in _registry_tools()}
        reply = ("<tool_call>\n<function=set_todos>\n<parameter=items>\n"
                 '["a\\u003c/parameter></function>b"]\n</parameter>\n</function>\n</tool_call>')
        calls = tf.parse_native_calls(reply, None, schemas, strict=True).calls
        assert [(c.name, c.args) for c in calls] == [
            ("set_todos", {"items": ["a</parameter></function>b"]})]

    def test_the_text_must_start_with_its_only_angle_bracket(self):
        for bad in ("x</p>", "<a<b>", "<"):
            with pytest.raises(ValueError):
                gbnf.literal_free_string_rules(bad)


def _registry_tools() -> list[Tool]:
    from localm.plugins.coder.agent.tooldefs import _build_openai_tool_defs
    return [Tool(f["name"], "", f["parameters"])
            for f in (d["function"] for d in _build_openai_tool_defs())]


GRAMMARS = {
    "lazy": lambda: gbnf.TOOL_CALLS_QWEN_XML,
    "after think": lambda: gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK,
    "forced": lambda: Q.forced_grammar(_registry_tools()),
    "choice": lambda: Q.choice_grammar(_registry_tools()),
}


@pytest.mark.parametrize("which", sorted(GRAMMARS))
class TestTheCallGrammars:
    def test_the_r31_reply_is_written_and_only_as_two_calls(self, which):
        grammar = GRAMMARS[which]()
        reply = R31_REPLY.lstrip("\n").replace("<parameter=runner>", "<parameter=path>")
        reply = reply.replace("run_tests", "read_file")
        assert _accepts(grammar, reply)
        merged = reply.replace("</function>\n</tool_call>\n<tool_call>\n<function=run_shell>",
                               "</function>\n</tool_call>\nmore of the value", 1)
        assert not _accepts(grammar, merged)

    @pytest.mark.parametrize("space", [" \n", "\n\n", "\r\n"])
    def test_white_space_after_a_loose_end_cannot_merge_two_calls(self, which, space):
        grammar = GRAMMARS[which]()
        one = ("<tool_call>\n<function=read_file>\n<parameter=path>\nr.py</parameter>" + space
               + "</function>\n</tool_call>")
        two = one + "\n" + Q.render_call("read_file", {"path": "w.py"})
        assert _accepts(grammar, two)
        assert not _accepts(grammar, one + "\nmore of the value\n</parameter>\n</function>\n"
                                           "</tool_call>")

    @pytest.mark.parametrize("shape", sorted(ENDS))
    def test_each_end_spelling_ends_a_value(self, which, shape):
        reply = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py" + ENDS[shape]
                 + "</function>\n</tool_call>")
        assert _accepts(GRAMMARS[which](), reply)

    def test_the_template_end_still_stands_in_a_value(self, which):
        content = 'f = """\n</parameter>\n</function>\n</tool_call>\n"""\n'
        reply = Q.render_call("write_file", {"path": "w.py", "content": content})
        assert _accepts(GRAMMARS[which](), reply)

    def test_the_grammar_passes_the_structure_check(self, which):
        gbnf.check_grammar_structure(GRAMMARS[which]())


class TestTheStrictReadingFollowsTheGrammar:
    """Replies the lazy grammar writes, read strictly, give back the calls they
    were built from."""

    def test_random_replies(self):
        grammar = gbnf.TOOL_CALLS_QWEN_XML
        rng = random.Random(3372)
        frags = ["a", "b = 1", "</parameter>", "</function>", " ", "\n", "<", "x</",
                 "</tool_call>", "<div>", "\t", "é"]
        checked = 0
        for _ in range(400):
            calls = []
            for _c in range(rng.randint(1, 3)):
                params = {}
                for key in rng.sample(["path", "content", "start"], rng.randint(0, 2)):
                    value = "".join(rng.choice(frags) for _ in range(rng.randint(0, 5)))
                    if (holds_loose_end("\n" + value) or tf.overrun_at(value) >= 0
                            or re.search(r"\n</parameter>\n", "\n" + value + "\n")
                            or value.endswith("\n")):
                        continue
                    params[key] = value
                calls.append(("read_file", params))
            parts = []
            for name, params in calls:
                body = "".join(f"<parameter={k}>\n{v}{rng.choice(list(ENDS.values()))}"
                               for k, v in params.items())
                parts.append(f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
            reply = "\n".join(parts)
            if not _accepts(grammar, reply):
                continue
            checked += 1
            found = tf.parse_native_calls(reply, NAMES, strict=True)
            assert [(c.name, c.args) for c in found.calls] == calls, repr(reply)
            assert not any(c.overrun for c in found.calls), repr(reply)
        assert checked > 150


#  Grammars of the other formats are unchanged

# sha256 (first 16 hex) of each grammar for the real registry, on the text and
# the token route, with the write_file tool as the registry describes it now.
OTHER_FORMATS = {
    (False, "HARMONY"): ("acbef942e0bb7266", "6ed1a6168f4d1c07", "5d09459401cc12d5"),
    (False, "JSON"): ("18ec0c0bcb6a1364", "9dee5d9bf7bcf7c1", "fc9824f76f1c5c48"),
    (False, "KIMI_K2"): ("e0403d63fc056992", "c86cf0e602af3993", "82931cd14384cd99"),
    (False, "LLAMA3_JSON"): ("19b0187fd927e35d", "3957bf98c148735f", "0da167e9df55b184"),
    (True, "HARMONY"): ("d06e6fabcc14fd1d", "d0191386c580bd27", "768e64baa154b1e2"),
    (True, "JSON"): ("18ec0c0bcb6a1364", "9dee5d9bf7bcf7c1", "fc9824f76f1c5c48"),
    (True, "KIMI_K2"): ("4adc37cba0762404", "39fc38d27fb0ce7b", "d2de0f0b0f43ba27"),
    (True, "LLAMA3_JSON"): ("19b0187fd927e35d", "3957bf98c148735f", "0da167e9df55b184"),
}


@pytest.mark.parametrize("route,name", sorted(OTHER_FORMATS))
def test_the_other_formats_grammars_are_byte_identical(route, name):
    tools = _registry_tools()
    fmt = getattr(tf, name)
    with tf.token_route(route):
        got = tuple(hashlib.sha256(getattr(fmt, kind)(tools).encode()).hexdigest()[:16]
                    for kind in ("lazy_grammar", "forced_grammar", "choice_grammar"))
    assert got == OTHER_FORMATS[(route, name)]


#  History and the live display

class TestHistory:
    def test_a_call_whose_value_would_read_back_otherwise_is_not_rewritten(self):
        bad = {"path": "w.py", "content": "a</parameter>\n</function>\nb"}
        good = {"path": "w.py", "content": "a = 1\n"}
        assert Q.renders_faithfully("write_file", good)
        assert not Q.renders_faithfully("write_file", bad)
        assert not Q.renders_faithfully("write_file", {"path": "w", "content": "x\n<parameter=y>\nz"})
        text = J.render_call("write_file", bad) + "\n" + J.render_call("write_file", good)
        first_end = len(J.render_call("write_file", bad))
        out = tf.rerender_calls(text, [(0, first_end, "write_file", bad),
                                       (first_end + 1, len(text), "write_file", good)], Q)
        assert out.startswith(J.render_call("write_file", bad) + "\n")
        assert out.endswith(Q.render_call("write_file", good))

    def test_a_json_call_holding_a_loose_end_stays_json_in_a_native_session(self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        assert agent.tool_format is Q
        bad = J.render_call("write_file", {"path": "w.py", "content": "a</parameter>\n</function>"})
        good = J.render_call("read_file", {"path": "r.py"})
        msg = agent._in_session_format({"role": "assistant", "content": bad}, Q)
        assert msg["content"] == bad
        msg = agent._in_session_format({"role": "assistant", "content": good}, Q)
        assert msg["content"] == Q.render_call("read_file", {"path": "r.py"})


class TestTheLiveDisplay:
    @pytest.mark.parametrize("step", [1, 3, 7])
    def test_the_r31_reply_shows_nothing(self, step):
        pieces = [R31_REPLY[i:i + step] for i in range(0, len(R31_REPLY), step)]
        shown = "".join(t for t, hidden in _ContextMixin._stream_hiding_tool_calls(
            iter(pieces), tool_names=NAMES) if not hidden)
        assert shown.strip() == ""


#  The agent

CODER_MODEL = "Qwen3-Coder-30B-A3B-Instruct-Q6_K"


def _make_agent(tmp_path: Path, signals=(tf.TOOL_FORMAT_QWEN3_CODER_XML, False, CODER_MODEL)):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = signals[2] if signals else "test-model"
    backend.native_tools = False
    if signals is None:
        del backend.tool_format_signals
    else:
        backend.tool_format_signals.return_value = signals
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, auto_approve=True)


def _sent(agent) -> list[str]:
    return [str(m.get("content", "")) for m in agent._messages if m.get("role") == "user"]


def _run_strict(agent, replies: list[str]) -> None:
    it = itertools.chain(replies, itertools.repeat("Done."))

    def call_llm(messages, interactive=False):
        agent._reply_grammar = (tf.TOOL_FORMAT_QWEN3_CODER_XML, False)
        return next(it)
    with patch.object(agent, "_call_llm", side_effect=call_llm):
        agent.run_task("do it")


class TestTheAgent:
    R31_LIKE = R31_REPLY.replace("run_tests", "read_file").replace(
        "<parameter=runner>\nunittest", "<parameter=path>\nr.py").replace(
        "run_shell", "write_file").replace(
        "<parameter=command>\ncd tests && python -m unittest discover -v 2>&1",
        "<parameter=path>\nw.py").replace("<parameter=timeout>\n60", "<parameter=content>\nx = 1")

    def test_both_calls_of_an_r31_reply_run_with_a_note(self, tmp_path):
        (tmp_path / "r.py").write_text("hello = 1\n")
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        _run_strict(agent, [self.R31_LIKE, "Done."])
        assert (tmp_path / "w.py").read_text() == "x = 1"
        sent = "\n".join(_sent(agent))
        assert "hello = 1" in sent
        assert ("[note] In your read_file call, the path value ended at a </parameter> "
                "not written on a line of its own") in sent

    THREE = "\n\n" + "\n".join(Q.render_call("write_file", {"path": p, "content": c})
                               for p, c in (("a.txt", "one"), ("b.txt", "two"), ("c.txt", "three")))

    @pytest.mark.parametrize("strict", [True, False])
    def test_three_clean_writes_are_three_calls_with_no_other_reading(self, strict):
        calls = parse_tool_calls(self.THREE, NAMES, strict=strict)
        assert [c.args["path"] for c in calls] == ["a.txt", "b.txt", "c.txt"]
        assert not any(_nc(c).open_reading or _nc(c).contingent_on is not None for c in calls)

    def test_three_clean_writes_run_in_one_turn_with_no_question(self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        _run_strict(agent, [self.THREE, "Done."])
        assert [(tmp_path / f).read_text() for f in ("a.txt", "b.txt", "c.txt")] == [
            "one", "two", "three"]
        agent.backend.chat.assert_not_called()
        sent = "\n".join(_sent(agent))
        assert "[ambiguous call]" not in sent and "[note]" not in sent

    def test_an_overrun_write_runs_nothing_before_the_answer(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "I am not sure."
        it = itertools.chain([TestOverrun.MISSING_CLOSE], itertools.repeat("Done."))
        with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
            agent.run_task("write w.py")
        assert not (tmp_path / "w.py").exists()
        question = agent.backend.chat.call_args.args[0][-1]["content"]
        assert question.startswith("[ambiguous call] Nothing ran. The content value of your "
                                   "write_file call holds <function=read_file>, the head")
        assert any("did NOT run" in s for s in _sent(agent))


#  A parameter written again after a loose </parameter>

_REPEATED = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py</parameter>\n"
             "<parameter=path>\nb.py\n</parameter>\n<parameter=content>\nx = 1\n</parameter>\n"
             "</function>\n</tool_call>\n")
_AFTER = Q.render_call("write_file", {"path": "c.py", "content": "y = 2"})
_STUTTER = ("<tool_call>\n<function=edit_file>\n<parameter=path>\na.py</parameter>\n"
            "<parameter=path>\na.py\n</parameter>\n<parameter=old>\nx = 1\n</parameter>\n"
            "<parameter=new>\nx = 2\n</parameter>\n</function>\n</tool_call>")


class TestARepeatedParameter:
    @pytest.mark.parametrize("strict", [True, False])
    def test_the_call_is_read_two_ways_and_the_next_call_is_read_too(self, strict):
        found = tf.parse_native_calls(_REPEATED + _AFTER, NAMES, strict=strict)
        assert found.unfinished == "" and found.malformed == []
        first, second = found.calls
        assert (first.name, first.args, first.repeated) == ("write_file", {"path": "a.py"}, "path")
        assert first.alternative is not None
        assert first.alternative.args == {"path": "b.py", "content": "x = 1"}
        assert first.end == first.alternative.end == len(_REPEATED) - 1
        assert first.open_reading and tf.covered_by(first, [second]) == []
        assert (second.name, second.args, second.open_reading, second.contingent_on) == (
            "write_file", {"path": "c.py", "content": "y = 2"}, False, None)

    def test_the_lazy_grammar_writes_it(self):
        assert _accepts(gbnf.TOOL_CALLS_QWEN_XML, _REPEATED + _AFTER)

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_repeat_whose_call_never_closes_is_unfinished_and_named(self, strict):
        text = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
                "<parameter=content>\nX</parameter>\n<parameter=content>\nY\n")
        found = tf.parse_native_calls(text, NAMES, strict=strict)
        assert found.calls == [] and found.unfinished == "write_file"
        assert unfinished_call(text, NAMES) == "write_file"

    def test_a_repeat_in_a_reply_a_closing_tag_follows_is_still_asked_about(self):
        text = _REPEATED.rstrip("\n") + "\nB\n</parameter>\n</function>\n</tool_call>"
        calls = parse_tool_calls(text, NAMES)
        assert len(calls) == 1
        nc = _nc(calls[0])
        assert nc.args == {"path": "a.py"} and nc.repeated == "path"
        assert nc.alternative is not None and nc.alternative.end == len(text)
        assert nc.alternative.args == {
            "path": "b.py", "content": "x = 1\n</parameter>\n</function>\n</tool_call>\nB"}

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_long_run_of_repeats_never_raises_and_the_next_call_is_read(self, strict):
        text = ("<tool_call>\n<function=write_file>\n"
                + "<parameter=path>\na</parameter>\n" * 3000
                + "<parameter=content>\nZ\n</parameter>\n</function>\n</tool_call>\n" + _AFTER)
        t0 = time.perf_counter()
        found = tf.parse_native_calls(text, NAMES, strict=strict)
        assert [(c.name, c.args) for c in found.calls] == [
            ("write_file", {"path": "a"}), ("write_file", {"path": "c.py", "content": "y = 2"})]
        alt = found.calls[0].alternative
        assert alt is not None and alt.args == {"path": "a", "content": "Z"}
        assert len(parse_tool_calls(text, NAMES, strict=strict)) == 2
        assert unfinished_call(text, NAMES) == ""
        Q.shorten_args(text)
        assert time.perf_counter() - t0 < 10.0

    @pytest.mark.parametrize("strict", [True, False])
    def test_further_repeats_give_b_from_the_last_repeat_on(self, strict):
        text = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py</parameter>\n"
                "<parameter=path>\nb.py</parameter>\n<parameter=path>\nc.py\n</parameter>\n"
                "<parameter=content>\nZ\n</parameter>\n</function>\n</tool_call>\n" + _AFTER)
        first, second = tf.parse_native_calls(text, NAMES, strict=strict).calls
        assert first.args == {"path": "a.py"}
        assert first.alternative is not None
        assert first.alternative.args == {"path": "c.py", "content": "Z"}
        assert ("B is the call with each parameter as last written:\npath (4 "
                "characters): c.py\ncontent") in tf.choice_message(first)
        assert second.args == {"path": "c.py", "content": "y = 2"}

    @pytest.mark.parametrize("strict", [True, False])
    def test_b_keeps_each_parameter_as_last_written(self, strict):
        text = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
                "<parameter=content>\nX</parameter>\n<parameter=content>\nY\n</parameter>\n"
                "</function>\n</tool_call>")
        (nc,) = tf.parse_native_calls(text, NAMES, strict=strict).calls
        assert nc.args == {"path": "a.py", "content": "X"}
        assert nc.alternative is not None
        assert nc.alternative.args == {"path": "a.py", "content": "Y"}

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_call_written_between_two_repeats_is_named(self, strict):
        text = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py</parameter>\n"
                "<parameter=path>\nb.py\n<tool_call>\n<function=write_file>\n<parameter=path>\n"
                "c.py</parameter>\n<parameter=path>\nd.py\n</parameter>\n</function>\n</tool_call>")
        (nc,) = tf.parse_native_calls(text, NAMES, strict=strict).calls
        assert nc.alternative is not None and nc.alternative.args == {"path": "d.py"}
        assert nc.overrun == "path"
        assert ("A path value of this call holds <function=write_file>, the head of another "
                "call or parameter") in tf.ambiguity_note(nc)
        assert "does NOT run in either reading" in tf.choice_message(nc)

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_call_the_second_reading_runs_over_is_named(self, strict):
        text = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py</parameter>\n"
                "<parameter=path>\nb.py\n<tool_call>\n<function=write_file>\n<parameter=path>\n"
                "c.py\n</parameter>\n<parameter=content>\nX\n</parameter>\n</function>\n</tool_call>")
        (nc,) = tf.parse_native_calls(text, NAMES, strict=strict).calls
        assert (nc.args, nc.repeated, nc.overrun) == ({"path": "a.py"}, "path", "path")
        said = ("A path value of this call holds <function=write_file>, the head of another "
                "call or parameter")
        assert said in tf.ambiguity_note(nc) and said in tf.choice_message(nc)
        assert "does NOT run in either reading" in tf.ambiguity_note(nc)

    @pytest.mark.parametrize("strict", [True, False])
    def test_after_the_template_end_a_repeated_parameter_is_still_asked_about(self, strict):
        text = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
                "<parameter=path>\nb.py\n</parameter>\n<parameter=content>\nx\n</parameter>\n"
                "</function>\n</tool_call>")
        calls = parse_tool_calls(text, NAMES, strict=strict)
        assert len(calls) == 1 and _nc(calls[0]).open_reading

    def test_the_question_shows_both_readings(self):
        nc = tf.parse_native_calls(_STUTTER, NAMES, strict=True).calls[0]
        msg = tf.choice_message(nc)
        assert msg.startswith("[ambiguous call] Nothing ran. Your edit_file call writes the "
                              "path parameter again")
        assert "A is the call as first read:\npath" in msg
        assert "B is the call with each parameter as last written:\npath" in msg
        assert "new (5 characters): x = 2" in msg
        assert tf.needs_choice(nc, ["read_file"])
        b = tf.apply_choice([nc], 0, "B")[0]
        assert b.args == {"path": "a.py", "old": "x = 1", "new": "x = 2"}
        assert b.end == nc.end and not b.open_reading and b.repeated == ""

    def test_a_call_only_b_takes_in_runs_with_a_and_the_question_says_so(self):
        text = _REPEATED + _AFTER + "\n</parameter>\n</function>\n</tool_call>"
        first, second = tf.parse_native_calls(text, NAMES, strict=False).calls
        assert second.contingent_on == 0 and tf.covered_by(first, [second]) == [second]
        msg = tf.choice_message(first, ["write_file"])
        assert "a call written there does NOT run with B" in msg
        assert "either reading" not in msg
        assert "B also takes in the call(s) written after it (write_file)" in msg
        assert tf.apply_choice([first, second], 0, "A")[1] is second

    def test_a_closing_tag_neither_reading_reaches_is_said(self):
        text = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py</parameter>\n"
                "<parameter=path>\nb.py</parameter>\n</function>\n</tool_call>\nmore\n"
                "</parameter>\n</function>\n</tool_call>")
        (nc,) = tf.parse_native_calls(text, NAMES, strict=False).calls
        assert nc.repeated == "path" and nc.unchecked
        assert ("It is followed by a closing tag such as </parameter> that neither reading "
                "may reach") in tf.ambiguity_note(nc)

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_plain_call_whose_longer_reading_repeats_offers_b_as_last_written(self, strict):
        text = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n"
                "<parameter=content>\nx\n</parameter>\n</function>\n</tool_call>\nmore\n"
                "hello</parameter>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n"
                "</tool_call>\n")
        (nc,) = tf.parse_native_calls(text, NAMES, strict=strict).calls
        assert nc.alternative is not None and nc.repeated == "path"
        assert nc.alternative.args["path"] == "b.txt"
        assert nc.alternative.args["content"].endswith("more\nhello")
        msg = tf.choice_message(nc)
        assert "A is the call as first read:\npath (5 characters): a.txt" in msg
        assert "B is the call with each parameter as last written:\npath (5 characters): " \
            "b.txt" in msg
        assert "it ran as first read (path, content)" in tf.ambiguity_note(nc)
        assert tf.apply_choice([nc], 0, "B")[0].args["path"] == "b.txt"

    def test_a_read_only_call_runs_its_first_reading_with_a_note(self):
        text = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py</parameter>\n"
                "<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>")
        nc = tf.parse_native_calls(text, NAMES, strict=True).calls[0]
        assert not tf.needs_choice(nc, ["read_file"])
        assert tf.ambiguity_note(nc).startswith(
            "[note] Your read_file call wrote the path parameter again")

    def test_the_live_display_hides_the_whole_call(self):
        text = "Writing.\n" + _REPEATED + _AFTER
        for step in (1, 4, 9):
            pieces = [text[i:i + step] for i in range(0, len(text), step)]
            shown = "".join(t for t, hidden in _ContextMixin._stream_hiding_tool_calls(
                iter(pieces), tool_names=NAMES) if not hidden)
            assert shown.strip() == "Writing.", repr(shown)

    def test_the_agent_asks_and_b_runs_the_complete_edit(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "B"
        _run_strict(agent, [_STUTTER, "Done."])
        assert (tmp_path / "a.py").read_text() == "x = 2\n"
        question = agent.backend.chat.call_args.args[0][-1]["content"]
        assert "writes the path parameter again" in question
        assert any("You answered B" in s for s in _sent(agent))

    def test_with_no_answer_nothing_runs_and_the_model_is_told(self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "I am not sure."
        _run_strict(agent, [_REPEATED + _AFTER, "Done."])
        assert not (tmp_path / "a.py").exists() and not (tmp_path / "b.py").exists()
        assert (tmp_path / "c.py").read_text() == "y = 2"
        assert any("did NOT run" in s for s in _sent(agent))

    def test_an_answer_that_repeats_again_does_not_run_and_the_model_is_told(self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = (
            "<tool_call>\n<function=write_file>\n<parameter=path>\nz.py\n</parameter>\n"
            "<parameter=content>\nBAD</parameter>\n<parameter=content>\nGOOD\n</parameter>\n"
            "</function>\n</tool_call>")
        _run_strict(agent, [_STUTTER, "Done."])
        assert not (tmp_path / "z.py").exists() and not (tmp_path / "a.py").exists()
        assert any("Your edit_file call did NOT run. Your write_file call written again "
                   "writes the content parameter again" in s for s in _sent(agent))

    def test_history_keeps_an_open_reply_as_written(self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        msg = agent._in_session_format({"role": "assistant", "content": _STUTTER}, J)
        assert msg["content"] == _STUTTER


#  A typed value is read by its JSON when it decodes whole

_NOTE = Tool("note", "", {"type": "object", "properties": {"items": {
    "type": "array", "items": {"type": "string", "maxLength": 40}}}, "required": ["items"]})
_NOTE_ITEMS = ["a</parameter></function>b", "c</parameter> <parameter=x>d"]
_NOTE_CALL = ("<tool_call>\n<function=note>\n<parameter=items>\n" + json.dumps(_NOTE_ITEMS)
              + "\n</parameter>\n</function>\n</tool_call>")
_ARRAY = {"t": {"type": "object", "properties": {"items": {"type": "array"}}}}


class TestATypedValueIsReadByItsJson:
    def test_the_forced_grammar_writes_a_bounded_string_holding_the_tag(self):
        assert _accepts(Q.forced_grammar([_NOTE]), _NOTE_CALL)

    @pytest.mark.parametrize("strict", [True, False])
    def test_it_parses_as_one_call(self, strict):
        found = tf.parse_native_calls(_NOTE_CALL + "\n" + _AFTER, {"note", "write_file"},
                                      {"note": _NOTE.parameters}, strict=strict)
        assert found.unfinished == "" and found.malformed == []
        assert [(c.name, c.args) for c in found.calls] == [
            ("note", {"items": _NOTE_ITEMS}), ("write_file", {"path": "c.py", "content": "y = 2"})]
        assert not any(c.open_reading for c in found.calls)

    def test_a_string_typed_value_still_ends_at_a_loose_end(self):
        text = ("<tool_call>\n<function=note>\n<parameter=items>\n[\"a</parameter>\n"
                "</function>\n</tool_call>")
        schemas = {"note": {"type": "object", "properties": {"items": {"type": "string"}}}}
        calls = tf.parse_native_calls(text, None, schemas, strict=True).calls
        assert [c.args for c in calls] == [{"items": '["a'}]

    @pytest.mark.parametrize("value", ['["a</parameter>', "say \"hi</parameter>",
                                       "[\"x\", 'y</parameter>"])
    def test_text_that_is_not_whole_json_still_ends_at_a_loose_end(self, value):
        text = ("<tool_call>\n<function=t>\n<parameter=items>\n" + value
                + "\n</function>\n</tool_call>")
        calls = tf.parse_native_calls(text, None, _ARRAY, strict=True).calls
        assert [c.args for c in calls] == [{"items": value[:-len("</parameter>")]}]

    @pytest.mark.parametrize("strict", [True, False])
    def test_values_that_are_not_json_read_as_before(self, strict):
        literal = ("<tool_call>\n<function=t>\n<parameter=items>\n['5\" pipe']\n</parameter>\n"
                   "</function>\n</tool_call>")
        assert [c.args for c in tf.parse_native_calls(literal, None, _ARRAY, strict=strict).calls] == [
            {"items": ['5" pipe']}]
        broken = ("<tool_call>\n<function=t>\n<parameter=items>\n[\"a 5\" pipe\"]\n</parameter>\n"
                  "</function>\n</tool_call>\n" + _AFTER)
        found = tf.parse_native_calls(broken, None, _ARRAY, strict=strict)
        assert [(c.name, c.args) for c in found.calls] == [
            ("t", {"items": '["a 5" pipe"]'}), ("write_file", {"path": "c.py", "content": "y = 2"})]

    def test_an_escaped_quote_does_not_close_the_string(self):
        items = ['q\\"</parameter></function>"x']
        text = ("<tool_call>\n<function=note>\n<parameter=items>\n" + json.dumps(items)
                + "\n</parameter>\n</function>\n</tool_call>")
        calls = tf.parse_native_calls(text, None, {"note": _NOTE.parameters}, strict=True).calls
        assert [c.args for c in calls] == [{"items": items}]

    def test_the_json_end_is_read_once_per_value(self):
        big = json.dumps(["x" * 100 + "</parameter></function>"] * 2000)
        text = ("<tool_call>\n<function=t>\n<parameter=items>\n" + big
                + "\n</parameter>\n</function>\n</tool_call>")
        decoded = []
        real = tf._JSON_DECODER.raw_decode

        def counting(s, idx=0):
            decoded.append(idx)
            return real(s, idx)
        with patch.object(tf._JSON_DECODER, "raw_decode", side_effect=counting):
            calls = tf.parse_native_calls(text, None, _ARRAY, strict=True).calls
        assert len(calls) == 1 and len(calls[0].args["items"]) == 2000
        assert len(decoded) == 1

    @pytest.mark.parametrize("step", [1, 2, 5])
    def test_the_live_display_hides_it(self, step):
        call = _NOTE_CALL.replace(json.dumps(_NOTE_ITEMS), json.dumps(
            ["a</parameter></function></tool_call>b", *_NOTE_ITEMS]))
        text = "Noting.\n" + call + "\nDone."
        pieces = [text[i:i + step] for i in range(0, len(text), step)]
        shown = "".join(t for t, hidden in _ContextMixin._stream_hiding_tool_calls(
            iter(pieces), tool_names={"note"}, schemas={"note": _NOTE.parameters})
            if not hidden)
        assert shown == "Noting.\n\nDone."

    @pytest.mark.parametrize("step", [1, 3])
    def test_the_live_display_reads_open_json_in_b_too(self, step):
        call = ("<tool_call>\n<function=note>\n<parameter=items>\n[\"x\"]</parameter>\n"
                "<parameter=items>\n[\"a</parameter></function></tool_call>b\", \"c\"]\n"
                "</parameter>\n</function>\n</tool_call>")
        text = "Noting.\n" + call + "\nDone."
        pieces = [text[i:i + step] for i in range(0, len(text), step)]
        shown = "".join(t for t, hidden in _ContextMixin._stream_hiding_tool_calls(
            iter(pieces), tool_names={"note"}, schemas={"note": _NOTE.parameters})
            if not hidden)
        assert shown == "Noting.\n\nDone."

    @pytest.mark.parametrize("value", ['["a", "b"', '["a'])
    def test_json_that_never_closes_hides_nothing_after_the_call(self, value):
        call = ("<tool_call>\n<function=note>\n<parameter=items>\n" + value
                + "\n</parameter>\n</function>\n</tool_call>")
        text = "Noting.\n" + call + "\nThe answer is 42.\n" + _NOTE_CALL + "\nEnd."
        pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
        shown = "".join(t for t, hidden in _ContextMixin._stream_hiding_tool_calls(
            iter(pieces), tool_names={"note"}, schemas={"note": _NOTE.parameters})
            if not hidden)
        assert shown == "Noting.\n\nThe answer is 42.\n\nEnd."

    def test_the_agent_reads_a_typed_registry_value_leniently(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        edits = [{"path": "a.py", "old": "x = 1", "new": "x = '</parameter></function>'"}]
        reply = ("<tool_call>\n<function=edit_files>\n<parameter=edits>\n" + json.dumps(edits)
                 + "\n</parameter>\n</function>\n</tool_call>")
        agent = _make_agent(tmp_path, signals=None)
        it = itertools.chain([reply], itertools.repeat("Done."))
        with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
            agent.run_task("edit a.py")
        assert (tmp_path / "a.py").read_text() == "x = '</parameter></function>'\n"
        msg = agent._in_session_format({"role": "assistant", "content": reply}, J)
        assert json.loads(msg["content"].split("<tool_call>")[1].split("</tool_call>")[0])[
            "args"] == {"edits": edits}

    @staticmethod
    def _edit_files_reply(new: str, more: int = 0) -> str:
        edits = [{"path": "a.py", "old": "x = 1", "new": new}]
        edits += [{"path": f"m{i}.py", "old": "a", "new": "b"} for i in range(more)]
        return ("<tool_call>\n<function=edit_files>\n<parameter=edits>\n" + json.dumps(edits)
                + "\n</parameter>\n</function>\n</tool_call>")

    def test_the_transcript_and_the_resume_recap_read_it(self, tmp_path):
        from localm.plugins.coder.sessions import recap_rows
        agent = _make_agent(tmp_path)
        agent._messages = [{"role": "user", "content": "edit a.py"},
                           {"role": "assistant",
                            "content": self._edit_files_reply("x = '</parameter></function>'")}]
        md = agent._write_session_markdown(tmp_path / "out.md").read_text(encoding="utf-8")
        assert "  - `edit_files`" in md and "(tool call)" not in md
        rows = recap_rows(agent._messages, {"edit_files"}, agent._call_schemas())
        assert [r["text"] for r in rows] == ["edit a.py", "(ran edit_files, no other output)"]

    def test_compaction_shortens_its_long_value(self, tmp_path):
        agent = _make_agent(tmp_path)
        reply = self._edit_files_reply("x = '</parameter></function>'", more=60)
        result = '<tool_result name="edit_files" status="ok">\nedited a.py\n</tool_result>'
        agent._messages = [{"role": "user", "content": "go"},
                           {"role": "assistant", "content": reply},
                           {"role": "user", "content": result},
                           {"role": "assistant", "content": reply},
                           {"role": "user", "content": result}]
        agent._drop_old_tool_output(0)
        assert "characters dropped from the context" in agent._messages[1]["content"]
        assert agent._messages[3]["content"] == reply

    def test_a_call_standing_in_a_tool_result_is_noticed(self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._note_foreign_text(self._edit_files_reply("x = '</parameter></function>'"))
        assert [c.args["edits"][0]["new"] for c in agent._foreign_calls.get("edit_files", [])] == [
            "x = '</parameter></function>'"]
