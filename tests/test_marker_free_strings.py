# SPDX-License-Identifier: AGPL-3.0-or-later
"""A JSON string of a Kimi or harmony call grammar never holds the text of a
control marker, and no other format's grammar changed."""

from __future__ import annotations

import hashlib

import pytest

from localm.inference import gbnf
from localm.inference import tool_formats as tf
from localm.inference.json_schema_grammar import (
    SchemaGrammarError, _Compiler, MAX_GRAMMAR_BYTES,
)
from localm.inference.tool_calling import Tool
from localm.textnorm import (
    HARMONY_RESERVED_MARKERS, KIMI_CALL_MARKERS, KIMI_RESERVED_MARKERS,
)
from tests._gbnf_matcher import Grammar

TOOLS = [
    Tool("read_file", "", {"type": "object", "properties": {
        "path": {"type": "string"}, "n": {"type": "integer"}}, "required": ["path"]}),
    Tool("run", "", {"type": "object", "properties": {
        "cmd": {"type": "string", "minLength": 1, "maxLength": 40}}, "required": ["cmd"]}),
]

SB, SE, CB, AB, CE = KIMI_CALL_MARKERS


def kimi(args: str, name: str = "read_file") -> str:
    return f"{SB}{CB}functions.{name}:0{AB}{args}{CE}{SE}"


def harmony(args: str, name: str = "read_file") -> str:
    return f"<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{args}"


KIMI_GRAMMARS = {
    "tools lazy": lambda: tf.KIMI_K2.lazy_grammar(TOOLS),
    "tools forced": lambda: tf.KIMI_K2.forced_grammar(TOOLS),
    "any lazy": lambda: gbnf.TOOL_CALLS_KIMI,
    "any forced": lambda: gbnf.TOOL_CALLS_KIMI_AFTER_THINK,
}
HARMONY_GRAMMARS = {
    "tools lazy": lambda: tf.HARMONY.lazy_grammar(TOOLS),
    "tools forced": lambda: tf.HARMONY.forced_grammar(TOOLS),
    "any lazy": lambda: gbnf.TOOL_CALLS_HARMONY,
}


def _accepts(grammar: str, text: str) -> bool:
    return Grammar(grammar).accepts(text)


@pytest.mark.parametrize("which", KIMI_GRAMMARS)
class TestKimiStrings:
    @pytest.mark.parametrize("marker", KIMI_RESERVED_MARKERS)
    def test_a_marker_inside_a_string_is_refused(self, which, marker):
        grammar = KIMI_GRAMMARS[which]()
        assert _accepts(grammar, kimi('{"path": "a.py"}'))
        assert not _accepts(grammar, kimi('{"path": "src' + marker + 'x"}'))
        assert not _accepts(grammar, kimi('{"path": "src' + marker + '"}'))

    @pytest.mark.parametrize("name", [m[2:-2] for m in KIMI_RESERVED_MARKERS if m.endswith("|>")])
    def test_each_marker_name_after_the_bar_is_refused(self, which, name):
        grammar = KIMI_GRAMMARS[which]()
        assert not _accepts(grammar, kimi('{"path": "<|' + name + '|>"}'))
        assert not _accepts(grammar, kimi('{"path": "<<|' + name + '|>"}'))

    @pytest.mark.parametrize("text", [
        "<", "<<", "<|", "a<", "a<|", "<<|", "<|x", "<|tool", "<|tool_call", "<|tool_call_en",
        "<|tool_call_end", "<|tool_call_end|", "<|im_", "<|im_end|", "<|tool_call_endx|>",
        "<|Tool_call_end|>", "|tool_call_end|>", "<tool_call_end|>", "<|tool_call_end>",
        "a <|b|> c", "<|<|", "x <| y", "if a<b and c|d: pass", "<|>", "<||>",
    ])
    def test_a_lone_or_partial_opener_stays_allowed(self, which, text):
        grammar = KIMI_GRAMMARS[which]()
        assert _accepts(grammar, kimi('{"path": "' + text + '"}')), text

    def test_an_escaped_bracket_does_not_open_a_marker(self, which):
        grammar = KIMI_GRAMMARS[which]()
        assert _accepts(grammar, kimi('{"path": "\\u003c|tool_call_end|>"}'))
        assert _accepts(grammar, kimi('{"path": "<\\\\|tool_call_end|>"}'))

    def test_a_marker_in_an_object_key_is_refused(self, which):
        grammar = KIMI_GRAMMARS[which]()
        if which.startswith("tools"):
            pytest.skip("the keys of a tool's object are literals")
        assert not _accepts(grammar, kimi('{"a<|tool_call_end|>": 1}', "any"))
        assert _accepts(grammar, kimi('{"a<|b": 1}', "any"))

    def test_a_marker_in_a_nested_string_is_refused(self, which):
        grammar = KIMI_GRAMMARS[which]()
        if which.startswith("tools"):
            pytest.skip("read_file has no nested value")
        assert not _accepts(grammar, kimi('{"x": ["a", {"y": "<|im_end|>"}]}', "any"))
        assert _accepts(grammar, kimi('{"x": ["a", {"y": "<|im"}]}', "any"))


def _bounded(lo, hi=None):
    schema = {"type": "string", "minLength": lo}
    if hi is not None:
        schema["maxLength"] = hi
    tool = Tool("run", "", {"type": "object", "properties": {"cmd": schema},
                            "required": ["cmd"]})
    return tf.KIMI_K2.lazy_grammar([tool])


@pytest.mark.parametrize("lo,hi", [(1, 40), (0, 5), (3, 3), (2, None), (0, 1), (5, 37)])
def test_a_bounded_string_keeps_its_length_and_its_openers(lo, hi):
    grammar = _bounded(lo, hi)
    top = (hi if hi is not None else lo + 6)
    for n in range(0, top + 3):
        for body in ("a" * n, "<" * n, "<|" * (n // 2) + "x" * (n % 2), "|" * n,
                     "a" * (n - 1) + "|" if n else ""):
            want = n >= lo and (hi is None or n <= hi)
            text = kimi('{"cmd": "' + body + '"}', "run")
            assert _accepts(grammar, text) == want, (lo, hi, body)
        escaped = "\\u003c" * n
        assert _accepts(grammar, kimi('{"cmd": "' + escaped + '"}', "run")) == (
            n >= lo and (hi is None or n <= hi)), (lo, hi, n)


def test_a_bounded_string_takes_a_lone_opener_and_refuses_a_marker():
    grammar = _bounded(1, 40)
    for body in ("a < b", "x<|y", "<", "<|", "<|tool_call_end", "<|tool_call_end|", "a|b", "<<|"):
        assert _accepts(grammar, kimi('{"cmd": "' + body + '"}', "run")), body
    for marker in (*KIMI_RESERVED_MARKERS, "<|x|>"):
        assert not _accepts(grammar, kimi('{"cmd": "a' + marker + 'b"}', "run")), marker
    assert not _accepts(grammar, kimi('{"cmd": ""}', "run"))
    assert not _accepts(grammar, kimi('{"cmd": "' + "a" * 41 + '"}', "run"))
    assert _accepts(grammar, kimi('{"cmd": "' + "a" * 40 + '"}', "run"))
    open_ended = _bounded(2)
    assert _accepts(open_ended, kimi('{"cmd": "' + "a<" * 40 + '"}', "run"))
    assert not _accepts(open_ended, kimi('{"cmd": "a"}', "run"))
    assert not _accepts(open_ended, kimi('{"cmd": "ab<|im_end|>"}', "run"))


def test_the_analysis_body_of_a_harmony_reply_refuses_every_marker():
    grammar = gbnf.TOOL_CALLS_HARMONY_AFTER_ANALYSIS
    tail = "<|end|><|start|>assistant" + harmony("{}", "f")
    head = "<|channel|>analysis<|message|>"
    assert _accepts(grammar, head + "reasoning" + tail)
    assert _accepts(grammar, head + "" + tail)
    for body in ("a<b", "x<|y", "<", "<|", "<|ca", "<|call", "<|call|", "a|b", "<<|"):
        assert _accepts(grammar, head + body + tail), body
    for marker in HARMONY_RESERVED_MARKERS:
        assert not _accepts(grammar, head + "x" + marker + "y" + tail), marker
    assert _accepts(grammar, head + "a" * 1900 + tail)
    assert not _accepts(grammar, head + "a" * 1901 + tail)
    forced = tf.HARMONY.forced_grammar(TOOLS)
    real_tail = "<|end|><|start|>assistant" + harmony('{"path": "a"}')
    assert _accepts(forced, head + "thinking" + real_tail)
    assert _accepts(forced, head + "a|b <|x" + real_tail)
    assert not _accepts(forced, head + "<|call|>" + real_tail)
    assert not _accepts(forced, head + "a|" * 3 + ">" + real_tail)


def test_a_bound_too_large_for_the_grammar_budget_is_refused_not_loosened():
    comp = _Compiler(None, KIMI_RESERVED_MARKERS)
    with pytest.raises(SchemaGrammarError):
        comp.visit({"type": "string", "minLength": 1, "maxLength": 1000}, "big")
    assert _Compiler(None, KIMI_RESERVED_MARKERS).visit(
        {"type": "string", "maxLength": 300}, "ok")


@pytest.mark.parametrize("which", HARMONY_GRAMMARS)
class TestHarmonyStrings:
    @pytest.mark.parametrize("marker", HARMONY_RESERVED_MARKERS)
    def test_a_marker_inside_a_string_is_refused(self, which, marker):
        grammar = HARMONY_GRAMMARS[which]()
        assert _accepts(grammar, harmony('{"path": "a.py"}'))
        assert not _accepts(grammar, harmony('{"path": "x' + marker + 'y"}'))

    @pytest.mark.parametrize("text", ["<", "<<", "<|", "<|ca", "<|call", "<|call|", "<|x|>",
                                      "a<|", "<|calls|>"])
    def test_a_lone_or_partial_opener_stays_allowed(self, which, text):
        grammar = HARMONY_GRAMMARS[which]()
        assert _accepts(grammar, harmony('{"path": "' + text + '"}')), text


def test_an_unrelated_marker_is_not_refused_in_a_kimi_string():
    grammar = tf.KIMI_K2.lazy_grammar(TOOLS)
    assert _accepts(grammar, kimi('{"path": "<|call|>"}'))
    assert _accepts(grammar, kimi('{"path": "<|eot_id|>"}'))


def test_the_marker_lists_come_from_textnorm_and_cover_every_kimi_call_marker():
    assert set(KIMI_CALL_MARKERS) <= set(KIMI_RESERVED_MARKERS)
    for marker in (*KIMI_RESERVED_MARKERS, *HARMONY_RESERVED_MARKERS):
        assert marker.startswith("<|") and marker.endswith("|>")


def test_the_rules_hold_one_state_per_marker_prefix():
    rules = gbnf.marker_string_rules(("<|ab|>", "<|ac|>"))
    states = [ln.split(" ::=")[0] for ln in rules.splitlines()]
    assert states == ["string", "sx-esc", "sx-0", "sx-lt"] + [f"sx-{i}" for i in range(1, 7)]
    assert rules.isascii()


def test_a_marker_must_open_with_the_bar():
    with pytest.raises(ValueError):
        gbnf.marker_string_rules(("<tool|>",))


def test_a_compiler_without_markers_keeps_the_plain_string():
    plain = _Compiler(None)
    plain.prim("string")
    text = plain.render("string")
    assert "sx-" not in text and "char*" in text
    marked = _Compiler(None, ("<|end|>",))
    marked.prim("string")
    text = marked.render("string")
    assert "sx-0" in text and "char*" not in text


def test_the_marker_rules_count_against_the_grammar_size_budget():
    comp = _Compiler(None, KIMI_RESERVED_MARKERS)
    comp.prim("string")
    assert comp.size == len(gbnf.marker_string_rules(KIMI_RESERVED_MARKERS))
    assert comp.size < MAX_GRAMMAR_BYTES // 4
    with pytest.raises(SchemaGrammarError):
        small = _Compiler(None, KIMI_RESERVED_MARKERS)
        small.size = MAX_GRAMMAR_BYTES - 10
        small.prim("string")


def test_the_grammars_pass_the_server_structure_check():
    for table in (KIMI_GRAMMARS, HARMONY_GRAMMARS):
        for make in table.values():
            gbnf.check_grammar_structure(make())


UNCHANGED = {
    "JSON.lazy_grammar": "18ec0c0bcb6a1364",
    "JSON.forced_grammar": "a4acac40e87d9b94",
    "JSON.choice_grammar": "f2ec01f534839ec9",
    "QWEN3_CODER_XML.lazy_grammar": "ad893e79d2dfa4fb",
    "QWEN3_CODER_XML.forced_grammar": "3d88f4bcbba44a61",
    "QWEN3_CODER_XML.choice_grammar": "2c01daea0b2cf5a3",
    "LLAMA3_JSON.lazy_grammar": "4f8de1e9a9c0b4c8",
    "LLAMA3_JSON.forced_grammar": "88d9b1e6cf2dfe73",
    "LLAMA3_JSON.choice_grammar": "f8ed6c6ee555939e",
    "TOOL_CALLS_AFTER_THINK": "cff2e9b43caa7191",
    "TOOL_CALLS_LLAMA3": "d20c02cd55e28644",
    "TOOL_CALLS_LLAMA3_AFTER_THINK": "4bc42846b9b89efc",
    "TOOL_CALLS_ONLY": "18ec0c0bcb6a1364",
    "TOOL_CALLS_QWEN_XML": "ad893e79d2dfa4fb",
    "TOOL_CALLS_QWEN_XML_AFTER_THINK": "fcb3f946fcdffd50",
}


def _digest(text: str) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()[:16]


@pytest.mark.parametrize("key", sorted(UNCHANGED))
def test_the_other_formats_grammars_are_byte_identical(key):
    head, _, kind = key.partition(".")
    if kind:
        text = getattr(getattr(tf, head), kind)(TOOLS)
    else:
        text = getattr(gbnf, head)
    assert _digest(text) == UNCHANGED[key]


def test_an_enum_or_property_name_holding_a_marker_is_refused_not_written():
    comp = _Compiler(None, HARMONY_RESERVED_MARKERS)
    with pytest.raises(SchemaGrammarError):
        comp.visit({"type": "object", "properties": {"e": {"enum": ["a", "<|end|>"]}}}, "h")
    with pytest.raises(SchemaGrammarError):
        _Compiler(None, KIMI_RESERVED_MARKERS).visit(
            {"type": "object", "properties": {"<|im_end|>": {"type": "string"}}}, "k")
    _Compiler(None).visit({"type": "object", "properties": {"e": {"enum": ["<|end|>"]}}}, "p")


def test_a_rule_named_sx_never_collides_with_a_marker_state():
    schema = {"$ref": "#/$defs/sx", "$defs": {"sx": {"type": "boolean"}}}
    comp = _Compiler(schema, KIMI_RESERVED_MARKERS)
    comp.rules["root"] = ""
    comp.refs["#"] = "root"
    names = [ln.split(" ::=")[0] for ln in comp.render(comp.visit(schema, "b")).splitlines()]
    assert len(names) == len(set(names))


def test_a_compiler_without_markers_keeps_the_names_of_the_schema():
    schema = {"type": "object", "properties": {"a": {"$ref": "#/$defs/sx-a"}},
              "$defs": {"sx-a": {"type": "integer"}}}
    comp = _Compiler(schema)
    comp.rules["root"] = ""
    comp.refs["#"] = "root"
    assert "sx-a ::= integer" in comp.render(comp.visit(schema, "root-body"))
