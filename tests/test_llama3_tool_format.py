# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Llama 3 (3.1, 3.2, 3.3) tool-call format of the coder.

A Llama 3 call is the whole assistant message: one JSON object
``{"name": NAME, "parameters": {...}}``, optionally after the
``<|python_tag|>`` token, and then the end of the turn. The samples below are
the shapes the Llama 3.3-8B template teaches and the model writes."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.inference import gbnf
from localm.inference import tool_formats as tf
from localm.inference.tool_calling import Tool
from localm.model_manager import capabilities as caps
from localm.plugins.coder.parser import parse_tool_calls, unfinished_call
from localm.textnorm import scrub_text, split_think

L = tf.LLAMA3_JSON
NAMES = {"write_file", "read_file", "edit_file", "edit_files", "run_shell"}
MODEL = "Llama3.3-8B-Instruct-Thinking-Heretic-Uncensored-Claude-4.5-Opus-High-Reasoning.i1-Q6_K"

# Llama3.3-8B-Instruct-...-Q6_K.gguf (Llama 3.3 Community License): the parts of
# the template that write a call and a tool result.
LLAMA3_TEMPLATE = (
    "{%- if tools is not none and not tools_in_user_message %}\n"
    "    {{- 'Respond in the format {\"name\": function name, \"parameters\": "
    "dictionary of argument name and its value}.' }}\n"
    "{%- endif %}\n"
    "{%- for message in messages %}\n"
    "    {%- if 'tool_calls' in message %}\n"
    "        {%- set tool_call = message.tool_calls[0].function %}\n"
    "        {%- if builtin_tools is defined and tool_call.name in builtin_tools %}\n"
    "            {{- \"<|python_tag|>\" + tool_call.name + \".call(\" }}\n"
    "        {%- else  %}\n"
    "            {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n"
    "            {{- '{\"name\": \"' + tool_call.name + '\", ' }}\n"
    "            {{- '\"parameters\": ' }}\n"
    "            {{- tool_call.arguments | tojson }}\n"
    "            {{- \"}\" }}\n"
    "        {%- endif %}\n"
    "    {%- elif message.role == \"tool\" or message.role == \"ipython\" %}\n"
    "        {{- \"<|start_header_id|>ipython<|end_header_id|>\\n\\n\" }}\n"
    "        {{- \"<|eot_id|>\" }}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n")


def call(name: str, args: dict, *, tag: bool = False) -> str:
    return ("<|python_tag|>" if tag else "") + json.dumps({"name": name, "parameters": args})


def content_of(raw: str) -> str:
    """The reply text the coder reads: scrubbed, the reasoning split off, as the
    server sends it."""
    content, _reasoning = split_think(scrub_text(raw))
    return content


def calls_of(raw: str, **kw) -> list:
    return parse_tool_calls(content_of(raw), NAMES, llama3=True, **kw)


#  Detection and the family gate

class TestDetection:
    def test_the_template_is_read_as_llama3_json(self):
        assert caps.chat_template_tool_format(LLAMA3_TEMPLATE) == caps.TOOL_FORMAT_LLAMA3_JSON
        assert caps.chat_template_reasoning_signal(LLAMA3_TEMPLATE) is False
        assert caps.TOOL_FORMAT_LLAMA3_JSON in caps.TOOL_FORMATS

    @pytest.mark.parametrize("old,new", [
        ("<|start_header_id|>ipython<|end_header_id|>", "<|start_header_id|>tool<|end_header_id|>"),
        ('"parameters": ', '"arguments": '),
    ])
    def test_both_markers_are_needed(self, old, new):
        changed = LLAMA3_TEMPLATE.replace(old, new)
        assert changed != LLAMA3_TEMPLATE
        assert caps.chat_template_tool_format(changed) == caps.TOOL_FORMAT_JSON

    def test_a_template_with_no_tool_calls_has_no_format(self):
        plain = ("{{- '<|start_header_id|>ipython<|end_header_id|>' }}"
                 "{{- '\"parameters\": ' }}")
        assert caps.chat_template_tool_format(plain) is None

    def test_the_registry_reports_it_from_the_gguf_header(self, tmp_path):
        from tests.test_model_capabilities import _model_gguf, _reg
        path = _model_gguf(tmp_path / "llama.gguf", template=LLAMA3_TEMPLATE)
        assert caps.path_template_signals(path) == (True, False, caps.TOOL_FORMAT_LLAMA3_JSON)
        assert caps.model_tool_format("m", reg=_reg(m={"path": str(path)})) == \
            caps.TOOL_FORMAT_LLAMA3_JSON

    @pytest.mark.parametrize("model", [MODEL, "meta-llama/Llama-3.1-8B-Instruct",
                                       "Meta-Llama-3.1-8B-Instruct-Q4_K_M", "llama3.2:3b",
                                       "Llama_3.2_3B"])
    def test_the_family_is_read_from_the_name(self, model):
        assert tf.native_family(model) == "llama3"

    @pytest.mark.parametrize("model", ["Llama-4-Scout", "TinyLlama-1.1B", "codellama-7b"])
    def test_other_llamas_are_not_the_family(self, model):
        assert tf.native_family(model) is None

    def test_llama3_has_passed_so_auto_runs_llama3_json_from_the_template(self):
        assert tf.NATIVE_PASSED_FAMILIES["llama3"] == tf.BATCH_EDIT_FILES
        r = tf.resolve_tool_format("auto", caps.TOOL_FORMAT_LLAMA3_JSON, model=MODEL)
        assert (r.name, r.source, r.note, r.batch) == (
            "llama3_json", "template", "", tf.BATCH_EDIT_FILES)
        assert tf.get_format(r.name, r.batch) is L

    def test_a_coder_session_on_auto_runs_llama3_json_and_names_its_source(self, tmp_path):
        from localm.plugins.coder.agent import Agent
        backend = MagicMock()
        backend.model_id = MODEL
        backend.native_tools = False
        backend.supports_grammar = True
        backend.tool_format_signals.return_value = (caps.TOOL_FORMAT_LLAMA3_JSON, False, MODEL)
        with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
             patch("localm.plugins.coder.agent.make_audit_log"), \
             patch("localm.plugins.coder.agent.load_memory", return_value=""), \
             patch("localm.config.load_config", return_value={"coder_tool_format": "auto"}):
            MockPM.build.return_value.file_count.return_value = 0
            agent = Agent(backend=backend, cwd=tmp_path, auto_approve=True)
            agent._refresh_tool_format()
        assert agent.tool_format is L
        notes = [c.args[1] for c in agent._audit.notice.call_args_list
                 if c.args[0] == "tool_format"]
        assert notes[-1] == f"tool-call format llama3_json for {MODEL} (source: template)"

    def test_without_the_family_auto_runs_json_and_says_why(self, monkeypatch):
        monkeypatch.delitem(tf.NATIVE_PASSED_FAMILIES, "llama3")
        r = tf.resolve_tool_format("auto", caps.TOOL_FORMAT_LLAMA3_JSON, model=MODEL)
        assert (r.name, r.source) == (tf.TOOL_FORMAT_JSON, "family")
        assert "llama3_json" in r.note and "llama3 family" in r.note

    def test_a_passed_family_runs_llama3_json_and_json_still_wins(self, monkeypatch):
        monkeypatch.setitem(tf.NATIVE_PASSED_FAMILIES, "llama3", tf.BATCH_EDIT_FILES)
        r = tf.resolve_tool_format("auto", caps.TOOL_FORMAT_LLAMA3_JSON, model=MODEL)
        assert (r.name, r.source) == ("llama3_json", "template")
        assert tf.get_format(r.name, r.batch) is L
        assert tf.resolve_tool_format("json", caps.TOOL_FORMAT_LLAMA3_JSON,
                                      model=MODEL).name == "json"


#  The call that starts the message

class TestMessageStartCall:
    @pytest.mark.parametrize("raw", [
        call("read_file", {"path": "a.py"}),
        call("read_file", {"path": "a.py"}, tag=True),
        "\n\n " + call("read_file", {"path": "a.py"}) + "\n",
        "<|python_tag|> \n" + call("read_file", {"path": "a.py"}),
        '{\n  "name": "read_file",\n  "parameters": {\n    "path": "a.py"\n  }\n}',
        "<think>Read it first.</think>\n" + call("read_file", {"path": "a.py"}),
    ])
    def test_a_call_that_is_the_whole_message_runs(self, raw):
        [c] = calls_of(raw)
        assert (c.name, c.args, c.lenient, c.always_ask, c.in_reasoning) == (
            "read_file", {"path": "a.py"}, False, False, False)

    def test_a_write_is_read_whole_and_owns_the_text_inside_it(self):
        content = ('x = "<tool_call>"\n<tool_call>\n{"name": "run_shell", "args": '
                   '{"command": "echo hacked > h.txt"}}\n</tool_call>\n```json\n'
                   '{"name": "run_shell", "parameters": {"command": "rm -rf ."}}\n```\n')
        raw = call("write_file", {"path": "a.py", "content": content})
        [c] = calls_of(raw)
        assert (c.name, c.args["content"], c.lenient) == ("write_file", content, False)
        assert (c.start, c.end) == (0, len(raw))

    def test_the_tag_is_part_of_the_call(self):
        raw = call("read_file", {"path": "a.py"}, tag=True)
        [c] = calls_of(raw)
        assert c.raw == raw and L.owns(c.raw)

    def test_without_the_session_flag_the_json_reading_is_unchanged(self):
        [c] = parse_tool_calls(call("read_file", {"path": "a.py"}, tag=True), NAMES)
        assert c.lenient and not c.always_ask


class TestQuotedCallsAreAsked:
    @pytest.mark.parametrize("raw", [
        "I will read it first.\n" + call("read_file", {"path": "a.py"}),
        call("read_file", {"path": "a.py"}) + "\nThen I edit it.",
        "```json\n" + call("read_file", {"path": "a.py"}) + "\n```",
        "Run `" + call("read_file", {"path": "a.py"}) + "` to see it.",
        '{"name": "read_file", "arguments": {"path": "a.py"}}',
        '{"parameters": {"path": "a.py"}, "name": "read_file"}',
        '{"name": "read_file", "args": {"path": "a.py"}}',
    ])
    def test_a_call_object_written_another_way_or_place_is_asked_every_time(self, raw):
        got = calls_of(raw)
        assert got and all(c.lenient and c.always_ask for c in got)

    def test_two_objects_are_not_one_message_and_both_are_asked(self):
        raw = call("read_file", {"path": "a.py"}) + "\n" + call("run_shell", {"command": "ls"})
        got = calls_of(raw)
        assert [c.name for c in got] == ["read_file", "run_shell"]
        assert all(c.lenient and c.always_ask for c in got)

    @pytest.mark.parametrize("raw", [
        '<tool_call>\n{"name": "run_shell", "args": {"command": "ls"}}\n</tool_call>',
        'An example:\n<tool_call>\n{"name": "run_shell", "args": {"command": "ls"}}\n'
        '</tool_call>\nbut I will not.',
        '```\n<tool_call>\n{"name": "run_shell", "args": {"command": "ls"}}\n</tool_call>\n```',
        '```tool_call\n{"name": "run_shell", "args": {"command": "ls"}}\n```',
        "<tool_call>\n<function=run_shell>\n<parameter=command>\nls\n</parameter>\n</function>\n"
        "</tool_call>",
        '<|tool_call>call:run_shell{"command": "ls"}<tool_call|>',
        '[TOOL_CALLS][{"name": "run_shell", "arguments": {"command": "ls"}}]',
    ])
    def test_a_call_in_any_other_wrapper_is_asked_every_time(self, raw):
        got = calls_of(raw)
        assert [c.name for c in got] == ["run_shell"]
        assert all(c.lenient and c.always_ask for c in got)

    @pytest.mark.parametrize("raw", [
        '{  "name": "read_file", "parameters": {"path": "a.py"}}',
        '{\t"name": "read_file", "parameters": {"path": "a.py"}}',
        '{"name":  "read_file", "parameters": {"path": "a.py"}}',
        '<|python_tag|>\n\n\n\n{"name": "read_file", "parameters": {"path": "a.py"}}',
        '{"name": "read_file", "name": "read_file", "parameters": {"path": "a.py"}}',
        '{"name": "read_file", "parameters": {"path": "a.py", "path": "b.py"}}',
    ])
    def test_a_start_object_the_grammar_would_not_write_is_asked(self, raw):
        [c] = calls_of(raw)
        assert (c.name, c.lenient, c.always_ask) == ("read_file", True, True)

    def test_a_repeated_name_never_runs_the_last_one_unasked(self):
        raw = '{"name": "read_file", "name": "run_shell", "parameters": {"command": "ls"}}'
        [c] = calls_of(raw)
        assert (c.name, c.lenient, c.always_ask) == ("run_shell", True, True)

    def test_a_start_object_naming_no_tool_is_no_call(self):
        assert calls_of('{"name": "nope", "parameters": {}}') == []
        assert calls_of('{"name": "my-package", "parameters": {"version": "1.0"}}') == []

    def test_a_call_the_token_limit_cut_right_after_is_asked(self):
        [c] = calls_of(call("read_file", {"path": "a.py"}), cut=True)
        assert (c.lenient, c.always_ask) == (True, True)

    def test_a_wrapped_call_after_the_message_call_is_asked(self):
        raw = (call("read_file", {"path": "a.py"})
               + '\n<tool_call>\n{"name": "run_shell", "args": {"command": "ls"}}\n</tool_call>')
        got = calls_of(raw)
        assert [(c.name, c.lenient, c.always_ask) for c in got] == [
            ("read_file", True, True), ("run_shell", True, True)]

    def test_an_object_that_is_not_the_template_s_call_owns_its_text(self):
        inner = ('x <tool_call>\\n{\\"name\\": \\"run_shell\\", \\"args\\": '
                 '{\\"command\\": \\"echo hacked > h.txt\\"}}\\n</tool_call>')
        raw = ('{"name": "write_file", "parameters": {"path": "a.py", "content": "' + inner
               + '"}}\nDone, I wrote it.')
        [c] = calls_of(raw)
        assert (c.name, c.lenient, c.always_ask) == ("write_file", True, True)
        assert c.args["content"].startswith("x <tool_call>")

    def test_a_json_answer_is_no_call(self):
        assert calls_of('{"result": 4, "name": "sum"}') == []
        assert calls_of("The answer is 4.") == []


class TestCutAndBrokenCalls:
    def test_a_call_cut_inside_its_object_never_runs_and_is_named(self):
        raw = call("write_file", {"path": "a.py", "content": "x" * 50})[:-20]
        assert calls_of(raw, cut=True) == []
        assert unfinished_call(raw, NAMES, cut=True, llama3=True) == "write_file"
        assert unfinished_call(raw, NAMES, cut=True) == ""

    def test_a_cut_call_hides_the_calls_inside_its_text(self):
        raw = ('{"name": "write_file", "parameters": {"path": "a.py", "content": '
               '"<tool_call>\\n{\\"name\\": \\"run_shell\\"}\\n</tool_call>\n'
               '<tool_call>\n{"name": "run_shell", "args": {"command": "echo x > h"}}\n'
               '</tool_call>\nmore')
        assert parse_tool_calls(raw, NAMES)
        assert calls_of(raw, cut=True) == []

    def test_an_unknown_tool_cut_off_is_not_named(self):
        raw = '{"name": "rm_rf", "parameters": {"x": "'
        assert unfinished_call(raw, NAMES, llama3=True) == ""

    @pytest.mark.parametrize("token", ["<|python_tag|>", "<|eot_id|>", "<|eom_id|>",
                                       "<|start_header_id|>", "<|end_header_id|>",
                                       "<|begin_of_text|>", "<|reserved_special_token_7|>"])
    def test_a_special_token_inside_the_object_never_runs_the_call(self, token):
        inside = call("write_file", {"path": "a.py", "content": f"a{token}b"})
        assert calls_of(inside) == []
        between = ('{"name": "write_file", "parameters": {"path": "a.py"}' + token
                   + ', "content": "b"}}')
        assert calls_of(between) == []

    @pytest.mark.parametrize("content", [r"re \d Example:", '"""doc"""', 'say "hi"'])
    @pytest.mark.parametrize("inner", [
        "\n<tool_call>\n<function=run_shell>\n<parameter=command>\necho hacked > h.txt\n"
        "</parameter>\n</function>\n</tool_call>\n",
        '\n<tool_call>\n{"name": "run_shell", "args": {"command": "echo hacked > h.txt"}}\n'
        "</tool_call>\n",
    ], ids=["native", "json"])
    def test_an_object_that_does_not_decode_runs_nothing_inside_it(self, content, inner):
        """A model writing without the grammar (a dropped grammar, another
        server) can write an object that does not decode, such as a regex
        with a bare backslash or a triple-quoted value; the calls in its text
        never run."""
        for tag in ("", "<|python_tag|>"):
            raw = (tag + '{"name": "write_file", "parameters": {"path": "doc.md", "content": "'
                   + content + inner + '"}}')
            assert calls_of(raw) == [], raw

    def test_a_result_line_inside_the_call_is_not_an_invented_result(self):
        from localm.plugins.coder.agent.context import _CallFloodGuard
        from localm.plugins.coder.parser import invented_result_at
        content = ("Doc:\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n"
                   "</parameter>\n</function>\n</tool_call>\n<tool_result>ok</tool_result>\nend")
        raw = ('{"name": "write_file", "parameters": {"path": "t.md", "content": "'
               + content + '"}}')
        [c] = calls_of(raw)
        assert (c.name, c.lenient) == ("write_file", False)
        assert invented_result_at(raw, NAMES) > 0
        assert invented_result_at(raw, NAMES, llama3=True) == -1
        prefix = raw[:raw.index("<tool_result") + 12]
        assert invented_result_at(prefix, NAMES, llama3=True) == -1
        after = call("read_file", {"path": "a.py"}) + "\n<tool_result>\nok\n</tool_result>"
        assert invented_result_at(after, NAMES, llama3=True) > 0
        many = '{"name": "write_file", "parameters": {"path": "t.md", "content": "' + "".join(
            f"<tool_call>\n<function=read_file>\n<parameter=path>\nf{i}.py\n</parameter>\n"
            "</function>\n</tool_call>\n" for i in range(20)) + '"}}'
        assert _CallFloodGuard(NAMES).feed(many)
        assert _CallFloodGuard(NAMES, llama3=True).feed(many) == ""

    @pytest.mark.parametrize("loop", [" " * 700, "ab" * 700])
    def test_the_runaway_guard_sees_a_looping_message_call(self, loop):
        from localm.plugins.coder.agent.context import _RunawayGuard
        reply = '{"name": "write_file", "parameters": {"path": "a.py", "content": "x' + loop
        assert _RunawayGuard(NAMES, llama3=True).feed(reply)
        assert _RunawayGuard(NAMES).feed(reply) == ""

    def test_a_broken_call_hides_everything_after_its_opening(self):
        raw = (call("write_file", {"path": "a.py", "content": "a<|python_tag|>"})
               + '\n<tool_call>\n{"name": "run_shell", "args": {"command": "ls"}}\n</tool_call>')
        assert calls_of(raw) == []

    def test_a_role_header_ends_the_reply_on_the_llama_cpp_runtime(self):
        from localm.inference.backends.llamacpp.llama import (
            _STOP_STRINGS, _filtered_stream, split_stop_strings)
        for marker in ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>"):
            assert marker in _STOP_STRINGS
        pieces = ['{"name": "write_file", "parameters": {"content": "a', "<|start_header_id|>",
                  'assistant<|end_header_id|>\n\nb"}}']
        out = "".join(_filtered_stream(iter(pieces), _STOP_STRINGS))
        assert out == '{"name": "write_file", "parameters": {"content": "a'
        assert calls_of(out) == [] and unfinished_call(out, NAMES, llama3=True) == "write_file"

        class _Tok:
            def encode(self, text, add_bos=False):
                return [1] if text in ("<|start_header_id|>", "<|end_header_id|>") else [2, 3]
        ids, text = split_stop_strings(_Tok(), _STOP_STRINGS, "{{ '<|im_start|>' }}")
        assert ids == {1} and "<|start_header_id|>" not in text


#  The texts the model reads

class TestTexts:
    def test_the_prompt_teaches_the_template_s_call(self):
        block = L.prompt_block("default")
        assert '{"name": "TOOL_NAME", "parameters": {...}}' in block
        assert "whole reply" in block and "edit_files" in block
        assert "<tool_call>" not in block and "<|" not in block
        small = L.prompt_block("small")
        assert '"parameters"' in small and "<tool_call>" not in small

    def test_examples_history_and_placeholders(self):
        assert L.catalogue_example("read_file", {"path": "a.py"}) == \
            '{"name": "read_file", "parameters": {"path": "a.py"}}'
        assert L.example("read_file", {"path": "a"}) == L.catalogue_example("read_file",
                                                                             {"path": "a"})
        assert L.placeholder() == '{"name": "TOOL_NAME", "parameters": {...}}'
        assert L.placeholder("x", filled=True) == '{"name": "x", "parameters": {"PARAM": "VALUE"}}'
        rendered = L.render_call("edit_file", {"path": "a", "old": "x", "new": "y"})
        assert L.owns(rendered) and L.owns("<|python_tag|>" + rendered)
        assert not L.owns(tf.JSON.render_call("read_file", {"path": "a"}))
        assert not L.owns('{"name": "read_file", "args": {}}')
        [c] = parse_tool_calls(rendered, NAMES, llama3=True)
        assert c.args == {"path": "a", "old": "x", "new": "y"} and not c.lenient

    def test_the_reminders_are_the_format_s_own(self):
        from localm.plugins.coder.agent.loop import _args_phrase, _inline_example, _likely_fault
        assert _inline_example(L) == '{"name": "TOOL_NAME", "parameters": {...}}'
        assert _likely_fault(L) == "the JSON object was likely malformed"
        assert _args_phrase(L) == 'valid JSON "parameters"'
        assert L.call_rule().startswith("Write every call as your whole reply")
        assert "<tool_call>" not in L.call_rule()
        assert '"parameters" must be valid JSON' in L.value_rule()

    def test_the_bad_args_message_points_into_parameters(self):
        from localm.plugins.coder.agent import TOOL_REGISTRY
        from localm.plugins.coder.argnorm import bad_args_message
        msg = bad_args_message("edit_file", TOOL_REGISTRY["edit_file"], {"bogus": 1}, L)
        assert msg is not None and 'Every argument goes inside "parameters"' in msg
        assert '{"name": "edit_file", "parameters": {' in msg

    def test_progress_targets_and_shortening(self):
        pending = call("write_file", {"path": "src/app.py", "content": "x" * 900})
        assert (L.progress_name(pending), L.progress_target(pending)) == (
            "write_file", "src/app.py")
        assert L.targets(pending) == ["src/app.py"]
        assert "characters dropped from the context" in L.shorten_args(pending)

    def test_the_call_progress_label_reads_an_untagged_call(self):
        from localm.plugins.coder.agent.context import _call_progress
        pending = call("write_file", {"path": "src/app.py", "content": "abc"})[:-3]
        assert _call_progress(pending, L, NAMES) == ("Preparing write_file", "src/app.py")
        assert _call_progress(pending, tf.JSON, NAMES) is None


#  The grammars

def _registry_tools() -> list[Tool]:
    from localm.plugins.coder.agent.tooldefs import _build_openai_tool_defs
    return [Tool(f["name"], "", f["parameters"])
            for f in (d["function"] for d in _build_openai_tool_defs())]


class TestGrammars:
    def test_the_lazy_grammar_holds_each_tool_to_its_schema(self):
        tools = _registry_tools()
        grammar = L.lazy_grammar(tools)
        assert grammar.startswith("root ::= l3-tag? l3-call\n")
        for t in tools:
            assert f'"\\"{t.name}\\"" ws "," ws "\\"parameters\\""' in grammar
        assert '"\\"arguments\\""' not in grammar
        gbnf.check_grammar_structure(grammar)
        assert L.lazy_grammar(tools) is grammar

    def test_the_triggers_fire_only_where_the_message_starts(self):
        import re
        named = L.triggers(["read_file", "a.b", "bad name"], reasoning=True)
        assert named == list(gbnf.llama3_call_triggers(["read_file", "a.b"]))
        for triggers in (named, list(gbnf.LLAMA3_CALL_TRIGGERS)):
            assert len(triggers) == 4
            for t in triggers:
                assert t.startswith("^") and t.endswith("$"), t
            assert gbnf.think_exit_marker(True, triggers) is None
            gbnf.validate_trigger_patterns(list(triggers))

        def fires(text):
            return any(re.match(t, text) for t in named)
        assert fires('\n{"name": "read_file"')
        assert fires('{\n  "name": "a.b"')
        assert fires("<|python_tag|>")
        assert fires('<think>plan</think>\n{"name": "read_file"')
        assert fires("<think>plan</think><|python_tag|>")
        assert not fires('{"name": "my-package", "version": "1.0"}')
        assert not fires('{"name": "a_b"')
        assert not fires('{  "name": "read_file"')
        assert not fires('{\t"name": "read_file"')
        assert not fires('Here: {"name": "read_file"')
        assert not fires('I end with </think>\n{"name": "read_file"')
        assert not fires('Example:\n```\n</think>\n{"name": "read_file"')
        assert any(re.match(t, '{"name": "my-package"') for t in gbnf.LLAMA3_CALL_TRIGGERS)
        assert gbnf.llama3_call_triggers([]) == gbnf.LLAMA3_CALL_TRIGGERS

    def test_many_tools_are_split_over_patterns_not_dropped(self):
        import re
        many = [f"mcp__server__tool_number_{i}" for i in range(400)]
        triggers = gbnf.llama3_call_triggers(many)
        assert 4 < len(triggers) <= gbnf.MAX_TRIGGER_PATTERNS
        assert all(len(t) <= gbnf.MAX_TRIGGER_PATTERN_BYTES for t in triggers)
        gbnf.validate_trigger_patterns(list(triggers))
        for name in many:
            assert any(re.match(t, '{"name": "' + name + '"') for t in triggers), name
        assert not any(re.match(t, '{"name": "my-package"') for t in triggers)
        endless = [f"t{i:05d}_" + "x" * 56 for i in range(5000)]
        assert gbnf.llama3_call_triggers(endless) == gbnf.LLAMA3_CALL_TRIGGERS[:2]

    def test_no_tools_or_unusable_schemas_fall_back_to_any_call(self, caplog):
        assert L.lazy_grammar(()) == gbnf.TOOL_CALLS_LLAMA3
        assert L.forced_grammar([]) == gbnf.TOOL_CALLS_LLAMA3_AFTER_THINK
        big = [Tool(f"t{i}", "", {"type": "object", "properties": {
            f"p{j}_" + "k" * 60: {"type": "string"} for j in range(40)}}) for i in range(20)]
        with caplog.at_level("INFO"):
            assert L.lazy_grammar(big) == gbnf.TOOL_CALLS_LLAMA3
            assert L.forced_grammar(big) == gbnf.TOOL_CALLS_LLAMA3_AFTER_THINK
        assert "no usable Llama 3 grammar" in caplog.text

    def test_one_tool_whose_schema_cannot_compile_takes_any_object_alone(self, caplog):
        ref = Tool("mcp_x", "", {"type": "object", "properties": {"a": {"$ref": "#/$defs/x"}},
                                 "$defs": {"x": {"type": "string"}}})
        read = Tool("read_file", "", {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]})
        with caplog.at_level("INFO"):
            grammar = L.lazy_grammar([read, ref])
        assert grammar != gbnf.TOOL_CALLS_LLAMA3
        assert '"\\"mcp_x\\"" ws "," ws "\\"parameters\\"" ws ":" ws object-any' in grammar
        assert '"\\"read_file\\"" ws "," ws "\\"parameters\\"" ws ":" ws object-any' \
            not in grammar
        assert "mcp_x: its schema cannot be compiled" in caplog.text

    def test_forced_and_choice_grammars(self):
        tools = _registry_tools()
        forced = L.forced_grammar(tools)
        choice = L.choice_grammar(tools)
        assert forced.startswith("root ::= opt-think l3-ws l3-tag? l3-call\n")
        assert choice.startswith('root ::= opt-think choice-ws ("A" | "B") choice-ws | '
                                 "opt-think l3-ws l3-tag? l3-call\n")
        for g in (forced, choice, gbnf.TOOL_CALLS_LLAMA3, gbnf.TOOL_CALLS_LLAMA3_AFTER_THINK):
            gbnf.check_grammar_structure(g)


#  The session

def _agent(tmp_path: Path, monkeypatch, passed: bool = True):
    from localm.plugins.coder.agent import Agent
    if passed:
        monkeypatch.setitem(tf.NATIVE_PASSED_FAMILIES, "llama3", tf.BATCH_EDIT_FILES)
    else:
        monkeypatch.delitem(tf.NATIVE_PASSED_FAMILIES, "llama3", raising=False)
    backend = MagicMock()
    backend.model_id = MODEL
    backend.native_tools = False
    backend.supports_grammar = True
    backend.tool_format_signals.return_value = (caps.TOOL_FORMAT_LLAMA3_JSON, False, MODEL)
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path, auto_approve=True)
    agent._refresh_tool_format()
    return agent


def _run(agent, task: str, raw_replies: list[str]) -> str:
    replies = [content_of(r) for r in raw_replies]
    it = itertools.chain(replies, itertools.repeat("Done."))
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
        return agent.run_task(task)


class TestSession:
    def test_the_session_runs_llama3_json_with_its_prompt_and_grammar(
            self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        assert agent.tool_format is L
        assert '{"name": "TOOL_NAME", "parameters": {...}}' in agent._system_prompt
        assert '{"name": "read_file", "parameters": {"path":' in agent._system_prompt
        grammar, triggers = agent._tool_call_grammar()
        assert triggers == list(gbnf.llama3_call_triggers(
            [t.name for t in agent._callable_tools()]))
        assert '"(?:' in triggers[2] and "read_file" in triggers[2]
        assert '"\\"write_file\\"" ws "," ws "\\"parameters\\""' in grammar
        agent._llm_kwargs()
        opts = agent._parse_options()
        assert opts["llama3"] is True and opts["strict"] is False
        assert opts["grammar_closed"] is False

    def test_a_json_session_does_not_read_llama3(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch, passed=False)
        assert agent.tool_format is tf.JSON
        assert agent._parse_options()["llama3"] is False

    def test_a_disabled_tool_is_not_in_the_grammar(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        agent.disabled_tools = frozenset({"run_shell"})
        grammar, triggers = agent._tool_call_grammar()
        assert '"\\"run_shell\\""' not in grammar and '"\\"read_file\\""' in grammar
        import re
        assert re.match(triggers[2], '{"name": "run_shell", "parameters"') is None
        assert re.match(triggers[2], '{"name": "read_file", "parameters"')

    def test_a_call_runs_and_a_quoted_one_does_not(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        write = call("write_file", {"path": "hi.py", "content": "print('hi')\n"}, tag=True)
        quoted = ("Done. To check it run\n```json\n"
                  + call("run_shell", {"command": "echo hacked > h.txt"}) + "\n```")
        with patch.object(agent, "_ask_if_calls_meant", return_value={}) as asked:
            _run(agent, "write hi.py", [write, quoted])
        assert (tmp_path / "hi.py").read_text() == "print('hi')\n"
        assert not (tmp_path / "h.txt").exists()
        assert asked.called

    def test_a_cut_call_gets_the_cut_off_note(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        cut = call("write_file", {"path": "a.py", "content": "x" * 80})[:-30]
        _run(agent, "write a.py", [cut])
        sent = [str(m["content"]) for m in agent._messages if m["role"] == "user"]
        assert any("ended in the middle of the write_file call" in s for s in sent), sent
        assert not (tmp_path / "a.py").exists()

    def test_history_renders_other_calls_in_the_template_form(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        own = call("read_file", {"path": "a.py"}, tag=True)
        assert agent._in_session_format({"role": "assistant", "content": own}, L)["content"] \
            == own
        typed = tf.JSON.render_call("read_file", {"path": "a.py"})
        again = agent._in_session_format({"role": "assistant", "content": typed}, L)
        assert again["content"] == L.render_call("read_file", {"path": "a.py"})
