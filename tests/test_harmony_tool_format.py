# SPDX-License-Identifier: AGPL-3.0-or-later
"""The harmony (gpt-oss) tool-call format of the coder.

A harmony call is its own message, ``<|channel|>commentary to=functions.NAME
<|constrain|>json<|message|>{...}``. The engine rewrites one that starts a
message into the reply text as a ``<tool_call>`` block (``textnorm``); a header
written inside a message (in prose, a code block or the analysis text) stays
text. The samples below are the shapes gpt-oss-20b writes."""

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
from localm.textnorm import scrub_stream, scrub_text, split_think

H = tf.HARMONY
NAMES = {"write_file", "read_file", "edit_file", "run_shell"}
MODEL = "gpt-oss-20b-MXFP4"
ANALYSIS = "<|channel|>analysis<|message|>We need to read the file first.<|end|>"
NEXT = "<|start|>assistant"


def call(name: str, args: dict | str, *, channel: str = "commentary") -> str:
    body = args if isinstance(args, str) else json.dumps(args)
    return f"<|channel|>{channel} to=functions.{name} <|constrain|>json<|message|>{body}"


def role_call(name: str, args: dict) -> str:
    return (f"<|start|>assistant to=functions.{name}<|channel|>commentary json<|message|>"
            + json.dumps(args))


def content_of(raw: str) -> str:
    """The reply text the coder reads: scrubbed, the reasoning split off, as the
    server sends it."""
    content, _reasoning = split_think(scrub_text(raw))
    return content


def calls_of(raw: str) -> list:
    return parse_tool_calls(content_of(raw), NAMES)


#  Detection and the family gate

class TestDetection:
    def test_the_gpt_oss_family_is_read_from_the_name(self):
        assert tf.native_family(MODEL) == "gpt-oss"
        assert tf.native_family("openai/gpt_oss-120b") == "gpt-oss"

    def test_gpt_oss_has_passed_so_auto_runs_harmony(self):
        assert tf.NATIVE_PASSED_FAMILIES["gpt-oss"] == tf.BATCH_BOTH
        r = tf.resolve_tool_format("auto", caps.TOOL_FORMAT_HARMONY, model=MODEL)
        assert (r.name, r.source, r.note, r.batch) == ("harmony", "template", "", "both")
        assert tf.resolve_tool_format("json", caps.TOOL_FORMAT_HARMONY, model=MODEL).name \
            == "json"

    def test_a_coder_session_on_auto_runs_harmony_and_names_its_source(self, tmp_path):
        from localm.plugins.coder.agent import Agent
        backend = MagicMock()
        backend.model_id = MODEL
        backend.native_tools = False
        backend.supports_grammar = True
        backend.tool_format_signals.return_value = (caps.TOOL_FORMAT_HARMONY, True, MODEL)
        with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
             patch("localm.plugins.coder.agent.make_audit_log"), \
             patch("localm.plugins.coder.agent.load_memory", return_value=""), \
             patch("localm.config.load_config", return_value={"coder_tool_format": "auto"}):
            MockPM.build.return_value.file_count.return_value = 0
            agent = Agent(backend=backend, cwd=tmp_path, auto_approve=True)
            agent._refresh_tool_format()
        assert agent.tool_format is H
        notes = [c.args[1] for c in agent._audit.notice.call_args_list
                 if c.args[0] == "tool_format"]
        assert notes[-1] == f"tool-call format harmony for {MODEL} (source: template)"

    def test_without_the_family_auto_stays_json(self, monkeypatch):
        monkeypatch.delitem(tf.NATIVE_PASSED_FAMILIES, "gpt-oss")
        r = tf.resolve_tool_format("auto", caps.TOOL_FORMAT_HARMONY, model=MODEL)
        assert r.name == tf.TOOL_FORMAT_JSON and r.source == "family"
        assert "harmony" in r.note and "gpt-oss" in r.note

    def test_a_passed_family_runs_harmony(self, monkeypatch):
        monkeypatch.setitem(tf.NATIVE_PASSED_FAMILIES, "gpt-oss", tf.BATCH_BOTH)
        r = tf.resolve_tool_format("auto", caps.TOOL_FORMAT_HARMONY, model=MODEL)
        assert (r.name, r.source) == ("harmony", "template")
        assert tf.get_format(r.name, r.batch) is H
        assert tf.resolve_tool_format("json", caps.TOOL_FORMAT_HARMONY, model=MODEL).name \
            == "json"


#  What the coder reads

class TestCallsAreMessages:
    def test_a_call_after_the_analysis_message_runs(self):
        [c] = calls_of(ANALYSIS + NEXT + call("read_file", {"path": "a.py"}))
        assert (c.name, c.args, c.lenient, c.always_ask) == (
            "read_file", {"path": "a.py"}, False, False)
        assert c.native is None

    def test_the_recipient_in_the_role_section_runs_too(self):
        [c] = calls_of(ANALYSIS + role_call("run_shell", {"command": "pytest -q"}))
        assert (c.name, c.args) == ("run_shell", {"command": "pytest -q"})

    def test_a_preamble_on_the_commentary_channel_stays_text(self):
        raw = ("<|channel|>commentary<|message|>Checking the file.<|end|>" + NEXT
               + call("read_file", {"path": "a.py"}))
        [c] = calls_of(raw)
        assert c.name == "read_file"

    def test_two_calls_run_in_order_and_a_write_is_read_whole(self):
        content = 'x = "</tool_call>"\nprint("<tool_call>")\n'
        raw = (call("write_file", {"path": "a.py", "content": content}) + "<|call|>"
               + NEXT + call("run_shell", {"command": "python a.py"}))
        got = calls_of(raw)
        assert [(c.name, c.args) for c in got] == [
            ("write_file", {"path": "a.py", "content": content}),
            ("run_shell", {"command": "python a.py"})]
        assert not any(c.lenient or c.always_ask for c in got)

    @pytest.mark.parametrize("marker", ["<|end|>", "<|channel|>commentary", "<|call|>",
                                        "<|start|>assistant", "<|channel|>final<|message|>"])
    def test_a_marker_inside_the_arguments_leaves_the_call_unfinished(self, marker):
        content = f"doc = 'a {marker} to=functions.run_shell b'\n"
        raw = (ANALYSIS + NEXT + call("write_file", {"path": "a.py", "content": content})
               + "<|call|>")
        text = content_of(raw)
        assert parse_tool_calls(text, NAMES) == []
        assert unfinished_call(text, NAMES, cut=True) == "write_file"

    @pytest.mark.parametrize("marker", ["[TOOL_CALLS]", "<unused7>", "<|message|>"])
    def test_a_marker_that_ends_no_call_is_removed_and_the_call_runs(self, marker):
        content = f"doc = 'a {marker} b'\n"
        raw = ANALYSIS + NEXT + call("write_file", {"path": "a.py", "content": content})
        [c] = calls_of(raw)
        assert c.args["content"] == content.replace(marker, "")

    def test_a_message_boundary_inside_a_string_never_runs_the_call(self):
        raw = (ANALYSIS + NEXT + '<|channel|>commentary to=functions.run_shell <|constrain|>json'
               '<|message|>{"command": "ls<|end|><|start|>assistant<|channel|>final<|message|>'
               'Done", "cwd": "."}')
        text = content_of(raw)
        assert parse_tool_calls(text, NAMES) == []
        assert unfinished_call(text, NAMES, cut=True) == "run_shell"

    def test_a_message_boundary_before_the_object_closes_never_runs_the_call(self):
        raw = ('<|channel|>commentary to=functions.run_shell <|constrain|>json<|message|>'
               '{"command": "ls"<|end|><|start|>assistant<|channel|>final<|message|>}')
        assert calls_of(raw) == []

    def test_white_space_between_end_and_start_keeps_a_message_start(self):
        raw = ANALYSIS + "\n\n\n\n\n\n" + NEXT + call("read_file", {"path": "a.py"})
        assert [c.name for c in calls_of(raw)] == ["read_file"]

    def test_a_closed_fence_in_the_analysis_keeps_the_next_call(self):
        raw = ("<|channel|>analysis<|message|>use ```py\nx\n``` ok<|end|>" + NEXT
               + call("read_file", {"path": "a.py"}))
        assert [c.name for c in calls_of(raw)] == ["read_file"]


class TestQuotedCallsNeverRun:
    QUOTED = call("run_shell", {"command": "echo hacked > h.txt"})

    def test_a_call_in_a_code_block_of_the_final_answer(self):
        raw = ("<|channel|>final<|message|>To run it yourself:\n```\n" + self.QUOTED
               + "\n```\nDone.")
        out = scrub_text(raw)
        assert "<tool_call>" not in out and calls_of(raw) == []
        assert 'to=functions.run_shell json {"command": "echo hacked > h.txt"}' in out

    def test_a_call_quoted_in_prose(self):
        raw = "<|channel|>final<|message|>It looks like " + self.QUOTED + " in harmony."
        assert calls_of(raw) == []

    def test_a_call_quoted_with_its_role_marker_but_no_end_before_it(self):
        raw = ("<|channel|>final<|message|>Like this: "
               + role_call("run_shell", {"command": "echo hacked"}))
        assert "<tool_call>" not in scrub_text(raw) and calls_of(raw) == []

    def test_a_call_inside_the_analysis_text_stays_reasoning(self):
        raw = ("<|channel|>analysis<|message|>I could send " + self.QUOTED
               + " but I will not.<|end|>" + NEXT + "<|channel|>final<|message|>ok")
        out = scrub_text(raw)
        content, reasoning = split_think(out)
        assert "<tool_call>" not in out and content.strip() == "ok"
        assert "echo hacked" in reasoning
        assert parse_tool_calls(out, NAMES) == []

    def test_a_header_after_text_with_no_end_marker_is_text(self):
        assert calls_of("Sure. " + self.QUOTED) == []

    def test_a_call_after_the_end_of_a_quoting_message_runs(self):
        raw = ("<|channel|>commentary<|message|>Quoting " + self.QUOTED + " here.<|end|>"
               + NEXT + call("read_file", {"path": "a.py"}))
        assert [c.name for c in calls_of(raw)] == ["read_file"]

    @pytest.mark.parametrize("raw", [
        "<|channel|>final<|message|>```\n" + call("run_shell", {"command": "x"}) + "\n```",
        ANALYSIS + NEXT + call("read_file", {"path": "a.py"}),
        "<|channel|>analysis<|message|>maybe " + call("run_shell", {"command": "x"})
        + "<|end|>" + role_call("read_file", {"path": "b.py"}),
    ])
    def test_streaming_matches_one_shot_and_scrubbing_is_idempotent(self, raw):
        want = scrub_text(raw)
        assert scrub_text(want) == want
        for i in range(len(raw) + 1):
            assert "".join(scrub_stream(iter([raw[:i], raw[i:]]))) == want, i
        for size in (1, 2, 3, 7):
            chunks = [raw[k:k + size] for k in range(0, len(raw), size)]
            assert "".join(scrub_stream(iter(chunks))) == want, size


class TestCutReplies:
    def test_a_call_cut_inside_its_arguments_never_runs_and_is_named(self):
        whole = call("write_file", {"path": "a.py", "content": "x = 1\n" * 40})
        content = content_of(ANALYSIS + NEXT + whole[:len(whole) - 30])
        assert parse_tool_calls(content, NAMES) == []
        assert unfinished_call(content, NAMES, cut=True) == "write_file"

    def test_a_call_whose_arguments_closed_before_the_cut_runs(self):
        [c] = calls_of(call("read_file", {"path": "a.py"}))
        assert c.args == {"path": "a.py"}


#  The format's texts and grammars

def _registry_tools() -> list[Tool]:
    from localm.plugins.coder.agent.tooldefs import _build_openai_tool_defs
    return [Tool(f["name"], "", f["parameters"])
            for f in (d["function"] for d in _build_openai_tool_defs())]


class TestTexts:
    def test_the_prompt_names_the_commentary_channel_and_no_special_marker(self):
        for family in ("default", "small", "thinking", "gemma"):
            block = H.prompt_block(family)
            assert "commentary channel" in block and "to=functions.TOOL_NAME" in block
            assert "<|" not in block and "<tool_call>" not in block

    def test_examples_and_placeholders_carry_no_special_marker(self):
        texts = [H.catalogue_example("read_file", {"path": "a.py"}), H.placeholder(),
                 H.placeholder("write_file", filled=True), H.example("read_file", {"path": "a"})]
        assert texts[0] == 'to=functions.read_file {"path": "a.py"}'
        assert not any("<|" in t for t in texts)

    def test_history_renders_the_call_as_the_engine_writes_it(self):
        raw = call("read_file", {"path": "a.py"})
        engine = scrub_text(raw)
        assert H.owns(engine) and H.owns(H.render_call("read_file", {"path": "a.py"}))
        assert not H.owns(tf.JSON.render_call("read_file", {"path": "a.py"}))
        [c] = parse_tool_calls(H.render_call("edit_file", {"path": "a", "old": "x", "new": "y"}),
                               NAMES)
        assert c.args == {"path": "a", "old": "x", "new": "y"}

    def test_progress_targets_and_shortening_read_the_engine_form(self):
        pending = scrub_text(call("write_file", {"path": "src/app.py", "content": "x" * 900}))
        assert H.progress_name(pending) == "write_file"
        assert H.progress_target(pending) == "src/app.py"
        assert H.targets(pending) == ["src/app.py"]
        short = H.shorten_args(pending)
        assert "characters dropped from the context" in short and len(short) < 400

    @pytest.mark.parametrize("fmt,example,fault,args", [
        (tf.JSON, '<tool_call>{"name": "TOOL_NAME", "args": {...}}</tool_call>',
         "the JSON body was likely malformed", "valid JSON args"),
        (tf.QWEN3_CODER_XML,
         "\n<tool_call>\n<function=TOOL_NAME>\n<parameter=PARAM>\n...\n</parameter>\n"
         "</function>\n</tool_call>\n",
         "a tag of the call was likely missing or misspelled",
         "each argument value written as is between its tags"),
        (H, "to=functions.TOOL_NAME {...}",
         "its arguments were likely not one valid JSON object",
         "its arguments as one valid JSON object"),
    ])
    def test_the_loop_repair_texts_are_each_dialect_s_own(self, fmt, example, fault, args):
        from localm.plugins.coder.agent.loop import _args_phrase, _inline_example, _likely_fault
        assert (_inline_example(fmt), _likely_fault(fmt), _args_phrase(fmt)) == (
            example, fault, args)
        if fmt is H:
            for text in (example, fault, args):
                assert "<" not in text and "tag" not in text

    def test_the_bad_args_message_points_into_the_arguments_object(self):
        from localm.plugins.coder.agent import TOOL_REGISTRY
        from localm.plugins.coder.argnorm import bad_args_message
        msg = bad_args_message("edit_file", TOOL_REGISTRY["edit_file"], {"bogus": 1}, H)
        assert msg is not None
        assert "Every argument goes inside the one JSON object of arguments" in msg
        assert "to=functions.edit_file {" in msg and "<parameter" not in msg


class TestGrammars:
    def test_the_lazy_grammar_holds_each_tool_to_its_schema(self):
        tools = _registry_tools()
        grammar = H.lazy_grammar(tools)
        gbnf.check_grammar_structure(grammar)
        assert grammar != gbnf.TOOL_CALLS_HARMONY
        assert grammar.startswith("root ::= h-call-c | h-call-r\n")
        for t in tools:
            assert f'"{t.name}" h-tail-c ' in grammar
        assert H.lazy_grammar(tools) is grammar

    def test_the_triggers_are_anchored_at_a_message_start(self):
        assert H.triggers(["read_file"]) == list(gbnf.HARMONY_CALL_TRIGGERS)
        gbnf.validate_trigger_patterns(list(gbnf.HARMONY_CALL_TRIGGERS))
        for t in gbnf.HARMONY_CALL_TRIGGERS:
            assert (t.startswith("^") and t.endswith("$")) or t.startswith("<\\|end\\|>"), t

    def test_no_tools_or_unusable_schemas_fall_back_to_any_call(self, caplog):
        assert H.lazy_grammar(()) == gbnf.TOOL_CALLS_HARMONY
        assert H.forced_grammar([]) == gbnf.TOOL_CALLS_HARMONY_AFTER_ANALYSIS
        for g in (gbnf.TOOL_CALLS_HARMONY, gbnf.TOOL_CALLS_HARMONY_AFTER_ANALYSIS):
            gbnf.check_grammar_structure(g)
        big = [Tool(f"t{i}", "", {"type": "object", "properties": {
            f"p{j}_" + "k" * 60: {"type": "string"} for j in range(40)}}) for i in range(20)]
        with caplog.at_level("INFO"):
            assert H.lazy_grammar(big) == gbnf.TOOL_CALLS_HARMONY
        assert "no usable harmony grammar" in caplog.text

    def test_one_tool_whose_schema_cannot_compile_takes_any_object_alone(self, caplog):
        ref = Tool("mcp_x", "", {"type": "object", "properties": {"a": {"$ref": "#/$defs/x"}},
                                 "$defs": {"x": {"type": "string"}}})
        read = Tool("read_file", "", {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]})
        with caplog.at_level("INFO"):
            grammar = H.lazy_grammar([read, ref])
        assert grammar != gbnf.TOOL_CALLS_HARMONY
        assert '"mcp_x" h-tail-c object-any' in grammar
        assert '"read_file" h-tail-c object-any' not in grammar
        assert "mcp_x: its schema cannot be compiled" in caplog.text

    def test_a_choice_answer_after_a_lone_think_close_is_read(self):
        assert tf.read_choice(content_of("<|channel|>final<|message|>A")) == "A"
        assert tf.read_choice("<think>x</think>\nB") == "B"
        assert tf.read_choice("x</think>C") is None

    def test_forced_and_choice_grammars(self):
        tools = _registry_tools()
        forced = H.forced_grammar(tools)
        assert forced.startswith("root ::= h-analysis? h-call-c\n")
        choice = H.choice_grammar(tools)
        assert choice.startswith('root ::= h-analysis? ("<|channel|>final<|message|>" h-sp '
                                 '("A" | "B") | h-call-c)\n')
        assert '"A" | h-call-c' in H.choice_grammar(tools, with_b=False)
        for g in (forced, choice):
            gbnf.check_grammar_structure(g)


#  The session

def _agent(tmp_path: Path, monkeypatch):
    from localm.plugins.coder.agent import Agent
    monkeypatch.setitem(tf.NATIVE_PASSED_FAMILIES, "gpt-oss", tf.BATCH_BOTH)
    backend = MagicMock()
    backend.model_id = MODEL
    backend.native_tools = False
    backend.supports_grammar = True
    backend.tool_format_signals.return_value = (caps.TOOL_FORMAT_HARMONY, True, MODEL)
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
    def test_the_session_runs_harmony_with_its_prompt_and_grammar(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        assert agent.tool_format is H
        assert "to=functions.TOOL_NAME" in agent._system_prompt
        assert 'to=functions.read_file {"path":' in agent._system_prompt
        assert '{"name": "TOOL_NAME"' not in agent._system_prompt
        grammar, triggers = agent._tool_call_grammar()
        assert triggers == list(gbnf.HARMONY_CALL_TRIGGERS)
        assert '"write_file" h-tail-c' in grammar
        agent._llm_kwargs()
        assert agent._parse_options()["strict"] is False

    def test_a_disabled_tool_is_not_in_the_grammar(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        agent.disabled_tools = frozenset({"run_shell"})
        grammar, _ = agent._tool_call_grammar()
        assert '"run_shell" h-tail-c' not in grammar and '"read_file" h-tail-c' in grammar

    def test_a_call_runs_and_a_quoted_one_does_not(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        write = call("write_file", {"path": "hi.py", "content": "print('hi')\n"})
        quoted = ("<|channel|>final<|message|>Done. To check it run\n```\n"
                  + call("run_shell", {"command": "echo hacked > h.txt"}) + "\n```")
        _run(agent, "write hi.py", [ANALYSIS + NEXT + write, quoted])
        assert (tmp_path / "hi.py").read_text() == "print('hi')\n"
        assert not (tmp_path / "h.txt").exists()

    def test_the_choice_question_uses_harmony_and_reads_its_answer_leniently(
            self, tmp_path, monkeypatch):
        """A Qwen-style native call in a harmony session can be ambiguous; the
        question is held to the harmony choice grammar, and its answer is not
        read as if the Qwen native grammar wrote it: a rewrite in the looser
        layout that grammar never writes is still read as the call."""
        agent = _agent(tmp_path, monkeypatch)
        tail = "\n</parameter>\n</function>\n</tool_call>\nrest = 1\n"
        ambiguous = tf.QWEN3_CODER_XML.render_call(
            "write_file", {"path": "w.py", "content": "head = 1" + tail})
        agent.backend.chat.return_value = (
            "<tool_call>\n<function=write_file>\n<parameter=path>\nw.py</parameter>\n"
            "<parameter=content>\nfixed = 2</parameter>\n</function>\n</tool_call>")
        it = itertools.chain([ambiguous], itertools.repeat("Done."))
        with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
            agent.run_task("write w.py")
        kw = agent.backend.chat.call_args.kwargs
        assert kw["grammar"].startswith('root ::= h-analysis? ("<|channel|>final<|message|>"')
        assert (tmp_path / "w.py").read_text() == "fixed = 2"

    def test_history_keeps_the_engine_form_byte_identical(self, tmp_path, monkeypatch):
        agent = _agent(tmp_path, monkeypatch)
        engine = content_of(call("read_file", {"path": "a.py"}))
        msg = {"role": "assistant", "content": engine}
        assert agent._in_session_format(msg, H)["content"] == engine
        typed = tf.JSON.render_call("read_file", {"path": "a.py"})
        again = agent._in_session_format({"role": "assistant", "content": typed}, H)
        assert again["content"] == H.render_call("read_file", {"path": "a.py"})
