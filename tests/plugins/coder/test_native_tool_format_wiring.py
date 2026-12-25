# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder runs in the session's tool-call format (``tool_formats``): the
prompt, the grammars, the parser, the stream hider, the history sent back, an
ambiguous native call (the model chooses A, B or a rewrite before a write runs)
and a group of native edit_file calls (applied all or none, one undo step).
On auto a model whose template teaches a format localm reads runs in that
format; the json setting keeps json, and the json path stays what it was."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.inference import gbnf
from localm.inference import tool_formats as tf
from localm.plugins.coder.agent.context import _ContextMixin, _call_progress
from localm.plugins.coder.parser import (
    looks_like_tool_attempt, parse_tool_calls, unfinished_call)

Q = tf.QWEN3_CODER_XML
J = tf.JSON
NAMES = {"write_file", "read_file", "edit_file", "edit_files", "run_shell"}
CODER_MODEL = "Qwen3-Coder-30B-A3B-Instruct-Q6_K"


def _write(content: str, path: str = "a.py") -> str:
    return Q.render_call("write_file", {"path": path, "content": content})


def _json_call(name: str, **args) -> str:
    return J.render_call(name, args) + "\n"


#  Agents

def _make_agent(tmp_path: Path, signals=(tf.TOOL_FORMAT_QWEN3_CODER_XML, False, CODER_MODEL),
                **kwargs):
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
        kwargs.setdefault("auto_approve", True)
        return Agent(backend=backend, cwd=tmp_path, **kwargs)


def _run(agent, task: str, replies: list[str]) -> str:
    it = itertools.chain(replies, itertools.repeat("Done."))
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
        return agent.run_task(task)


def _nc(call) -> tf.NativeCall:
    assert call.native is not None
    return call.native


def _open(call) -> bool:
    return _nc(call).open_reading


def _sent(agent) -> list[str]:
    return [str(m.get("content", "")) for m in agent._messages if m.get("role") == "user"]


#  Q1: the format a session runs in

class TestAutoIsNative:
    def test_a_native_template_runs_its_format_on_auto(self):
        r = tf.resolve_tool_format("auto", tf.TOOL_FORMAT_QWEN3_CODER_XML, model=CODER_MODEL)
        assert (r.name, r.source, r.note, r.batch) == (
            "qwen3_coder_xml", "template", "", tf.BATCH_BOTH)

    @pytest.mark.parametrize("fmt,model,batch", [
        (tf.TOOL_FORMAT_QWEN3_CODER_XML, "Qwen3.5-9B-Q6_K", tf.BATCH_BOTH),
        (tf.TOOL_FORMAT_QWEN3_CODER_XML, "Nanbeige4.2-3B-Q4_K_M", tf.BATCH_BOTH),
        (tf.TOOL_FORMAT_HARMONY, "gpt-oss-20b-MXFP4", tf.BATCH_BOTH),
        (tf.TOOL_FORMAT_LLAMA3_JSON, "Llama-3.3-8B-Instruct", tf.BATCH_EDIT_FILES),
        (tf.TOOL_FORMAT_KIMI_K2, "Kimi-Linear-48B-A3B-Instruct", tf.BATCH_BOTH),
        (tf.TOOL_FORMAT_QWEN3_CODER_XML, "my-model", tf.BATCH_BOTH),
        (tf.TOOL_FORMAT_KIMI_K2, None, tf.BATCH_BOTH),
    ])
    def test_every_format_localm_reads_runs_on_auto(self, fmt, model, batch):
        r = tf.resolve_tool_format("auto", fmt, model=model)
        assert (r.name, r.source, r.batch) == (fmt, "template", batch)
        assert tf.get_format(r.name, r.batch).name == fmt

    def test_every_detected_format_has_a_reader(self):
        from localm.model_manager import capabilities as caps
        for fmt in caps.TOOL_FORMATS:
            assert tf.get_format(fmt).name == fmt
            assert tf.resolve_tool_format("auto", fmt, model="m").name == fmt

    @pytest.mark.parametrize("detected", [None, "json", "some_other_format"])
    @pytest.mark.parametrize("model", [CODER_MODEL, "Meta-Llama-3.1-8B-Instruct"])
    def test_a_template_with_no_native_format_runs_json(self, detected, model):
        r = tf.resolve_tool_format("auto", detected, model=model)
        assert (r.name, r.batch) == ("json", tf.BATCH_BOTH)

    def test_a_family_s_batch_shape_comes_from_its_entry(self, monkeypatch):
        monkeypatch.setitem(tf.NATIVE_FAMILIES, "qwen3.5",
                            (tf.NATIVE_FAMILIES["qwen3.5"][0], tf.BATCH_EDIT_FILE))
        r = tf.resolve_tool_format("auto", tf.TOOL_FORMAT_QWEN3_CODER_XML,
                                   model="Qwen3.5-9B-Q6_K")
        assert (r.name, r.source, r.batch) == ("qwen3_coder_xml", "template", "edit_file")
        assert tf.get_format(r.name, r.batch).prompt_block("default").count(
            "several edit_file calls") == 1
        assert "edit_files" not in tf.get_format(r.name, r.batch).prompt_block("default")

    @pytest.mark.parametrize("fmt", [tf.TOOL_FORMAT_QWEN3_CODER_XML, tf.TOOL_FORMAT_HARMONY,
                                     tf.TOOL_FORMAT_LLAMA3_JSON, tf.TOOL_FORMAT_KIMI_K2])
    def test_the_json_setting_wins_over_every_native_format(self, fmt):
        r = tf.resolve_tool_format("json", fmt, model=CODER_MODEL)
        assert (r.name, r.source) == ("json", "override")

    def test_families_are_read_from_the_name(self):
        assert tf.native_family("Qwen3.5-9B-The-Defiant-Fable-MTP-Q6_K") == "qwen3.5"
        assert tf.native_family("Nanbeige4.2-3B-Q4_K_M") == "nanbeige"
        assert tf.native_family(CODER_MODEL) == "qwen3-coder"
        assert tf.native_family("Qwen2.5-Coder-7B-Instruct") is None


class TestSessionFormat:
    def test_a_native_template_turns_the_session_native_and_rebuilds_the_prompt(
            self, tmp_path):
        agent = _make_agent(tmp_path)
        assert agent.tool_format is J and "<function=" not in agent._system_prompt
        assert agent._refresh_tool_format() is True
        assert agent.tool_format.name == "qwen3_coder_xml"
        assert "<function=TOOL_NAME>" in agent._system_prompt
        assert '{"name": "TOOL_NAME"' not in agent._system_prompt
        assert '<function=read_file>\n<parameter=path>' in agent._system_prompt
        assert agent._refresh_tool_format() is False
        agent._audit.notice.assert_any_call(
            "tool_format", f"tool-call format qwen3_coder_xml for {CODER_MODEL} "
                           "(source: template)")

    def test_the_json_setting_keeps_the_session_json_and_the_prompt_untouched(self, tmp_path):
        agent = _make_agent(tmp_path)
        before = agent._system_prompt
        with patch("localm.config.load_config", return_value={"coder_tool_format": "json"}):
            agent._refresh_tool_format()
        assert agent.tool_format is J and agent._system_prompt == before

    def test_a_backend_without_signals_runs_json(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent._refresh_tool_format()
        assert agent.tool_format is J

    def test_a_model_switch_to_a_json_model_switches_back(self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        agent.backend.tool_format_signals.return_value = ("json", True, "Qwen3-8B")
        assert agent._refresh_tool_format() is True
        assert agent.tool_format is J and "<function=TOOL_NAME>" not in agent._system_prompt


#  Grammars

class TestGrammars:
    def _agent(self, tmp_path, reasoning):
        agent = _make_agent(tmp_path, signals=(tf.TOOL_FORMAT_QWEN3_CODER_XML, reasoning,
                                               CODER_MODEL))
        agent.backend.supports_grammar = True
        agent._refresh_tool_format()
        return agent

    def test_the_lazy_grammar_and_triggers_are_the_format_s(self, tmp_path):
        pair = self._agent(tmp_path, False)._tool_call_grammar()
        assert pair is not None
        grammar, triggers = pair
        assert grammar == gbnf.TOOL_CALLS_QWEN_XML
        assert triggers[0] == gbnf.TOOL_CALL_TRIGGER and len(triggers) == 2
        assert "write_file" in triggers[1]

    def test_a_reasoning_template_arms_only_the_wrapper_trigger(self, tmp_path):
        pair = self._agent(tmp_path, True)._tool_call_grammar()
        assert pair is not None
        assert pair[1] == [gbnf.TOOL_CALL_TRIGGER]

    def test_the_forced_grammar_is_native_and_the_reply_is_read_strictly(
            self, tmp_path):
        agent = self._agent(tmp_path, False)
        agent._force_tool_grammar = True
        kw = agent._llm_kwargs()
        assert "x-call" in kw["grammar"] and "<function=write_file>" in kw["grammar"]
        assert "grammar_triggers" not in kw
        gbnf.check_grammar_structure(kw["grammar"])
        assert agent._parse_options()["strict"] is True

    def test_a_json_session_keeps_today_s_grammars(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent._refresh_tool_format()
        assert agent._tool_call_grammar() == (gbnf.TOOL_CALLS_ONLY, [gbnf.TOOL_CALL_TRIGGER])
        agent._llm_kwargs()
        assert agent._parse_options()["strict"] is False


#  The parser

class TestParser:
    @pytest.mark.parametrize("strict", [False, True])
    def test_adversarial_values_come_back_whole(self, strict):
        values = [
            'say "hi" and {"a": "b"}', "C:\\path\\new\\t \\n \\\\", "a\r\nb\r\n", "",
            "ends with a newline\n", 'x = "</parameter>" + y', "</tool_call> in a line",
            '{"name": "write_file", "args": {"path": "x"}}', "h\u00e9llo \u4e2d \U0001F600",
            "x\n</parameter>\nprose after the closing sequence",
        ]
        for value in values:
            calls = parse_tool_calls(_write(value), NAMES, strict=strict)
            assert [(c.name, c.args["content"]) for c in calls] == [("write_file", value)]
            assert calls[0].native is not None and not calls[0].lenient

    def test_a_json_call_inside_a_native_value_never_runs(self):
        inner = _json_call("run_shell", command="rm -rf build")
        calls = parse_tool_calls(_write(inner + "more\n"), NAMES)
        assert [c.name for c in calls] == ["write_file"]

    def test_a_cut_native_call_never_runs_and_a_json_call_in_it_is_asked_about(self):
        whole = _write('x = "</tool_call>"\n' + _json_call("run_shell", command="rm x")
                       + "rest of the file\n" * 3)
        for cut in (whole[:len(whole) - 30], whole[:len(whole) - 80]):
            assert [(c.name, c.lenient) for c in parse_tool_calls(cut, NAMES)] == [
                ("run_shell", True)]
            assert unfinished_call(cut, NAMES) == "write_file"

    def test_a_bare_native_call_is_read_and_one_of_an_unknown_name_is_an_invented_call(self):
        bare = "<function=read_file>\n<parameter=path>\nx.py\n</parameter>\n</function>"
        assert [(c.name, c.args) for c in parse_tool_calls(bare, NAMES)] == [
            ("read_file", {"path": "x.py"})]
        # Opening the reply, it is a call of a tool that does not exist; after
        # other text it is no call.
        assert [(c.name, c.invented) for c in parse_tool_calls(
            bare.replace("read_file", "nope"), NAMES)] == [("nope", True)]
        assert parse_tool_calls("Like this:\n" + bare.replace("read_file", "nope"),
                                NAMES) == []

    def test_a_broken_native_call_is_an_attempt(self):
        assert looks_like_tool_attempt("<function=read_file>\n<parameter=path>\nx", NAMES)

    def test_values_are_typed_by_the_schema(self):
        call = Q.render_call("tree", {"path": ".", "max_depth": 3})
        schemas = {"tree": {"type": "object", "properties": {
            "path": {"type": "string"}, "max_depth": {"type": "integer"}}}}
        got = parse_tool_calls(call, {"tree"}, schemas=schemas)
        assert got[0].args == {"path": ".", "max_depth": 3}

    def test_json_replies_parse_as_before(self):
        reply = "Reading.\n" + _json_call("read_file", path="a.py")
        calls = parse_tool_calls(reply, NAMES)
        assert [(c.name, c.args, c.native) for c in calls] == [
            ("read_file", {"path": "a.py"}, None)]


#  The live display

def _shown(stream: str, step: int = 3) -> str:
    pieces = [stream[i:i + step] for i in range(0, len(stream), step)]
    return "".join(t for t, hidden in _ContextMixin._stream_hiding_tool_calls(
        iter(pieces), tool_names=NAMES) if not hidden)


class TestStreamHider:
    def test_a_native_call_whose_value_holds_a_tool_call_close_is_hidden_whole(self):
        reply = "Writing it.\n" + _write('s = "</tool_call>"\nprint(s)\n') + "\nDone."
        assert _shown(reply) == "Writing it.\n\nDone."

    def test_a_bare_native_call_is_hidden(self):
        bare = "<function=read_file>\n<parameter=path>\nx.py\n</parameter>\n</function>"
        assert _shown("ok\n" + bare + "\nafter") == "ok\n\nafter"

    def test_a_function_tag_in_prose_is_shown(self):
        text = "Use <function=read_file> carefully, or <function=foo>.\n"
        assert _shown(text) == text

    def test_cd40_a_bare_json_call_is_hidden(self):
        reply = ('I will write it.\n{"name": "write_file", "args": {"path": "a.py", '
                 '"content": "x = {\\"k\\": 1}"}}\nDone.')
        assert _shown(reply) == "I will write it.\n\nDone."

    @pytest.mark.parametrize("text", [
        'A config:\n{"name": "my-app", "version": 2}\nend',
        'Inline {"name": "write_file"} in a sentence is text.',
        '{"x": {"name": "read_file", "args": {}}}\n',
        "{\n  \"version\": 1\n}\n",
    ])
    def test_cd40_a_json_object_that_is_not_a_call_is_shown_in_full(self, text):
        assert _shown(text) == text

    def test_cd40_the_terminal_prints_no_raw_json_and_the_call_is_still_read(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        reply = ('Writing the server now.\n{"name": "write_file", "args": {"path": '
                 '"server.py", "content": "print(\\"hi\\")\\n"}}\n')
        agent.backend.chat_stream.side_effect = lambda *a, **k: iter(
            [reply[i:i + 5] for i in range(0, len(reply), 5)])
        printed: list[str] = []
        full = agent._stream_and_record([{"role": "user", "content": "x"}],
                                        on_token=printed.append, on_reasoning=lambda p: None)
        assert "".join(printed) == "Writing the server now.\n\n"
        calls = parse_tool_calls(full, NAMES)
        assert [(c.name, c.args["path"]) for c in calls] == [("write_file", "server.py")]

    def test_progress_reads_a_native_call(self):
        pending = "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/a.py\n</par"
        want = ("Preparing write_file", "src/a.py \u00b7 4 lines")
        assert _call_progress(pending, Q, NAMES) == want
        assert _call_progress(pending, J, NAMES) == want


#  History

class TestHistory:
    def test_a_native_call_in_a_json_session_is_sent_back_as_json(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        reply = "Sure.\n" + Q.render_call("read_file", {"path": "a.py"})
        agent._messages = [{"role": "user", "content": "x"},
                           {"role": "assistant", "content": reply}]
        sent = agent._build_messages()[-1]["content"]
        assert sent == "Sure.\n" + J.render_call("read_file", {"path": "a.py"})
        assert agent._messages[-1]["content"] == reply

    def test_a_json_session_without_native_calls_sends_the_same_objects(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        msg = {"role": "assistant", "content": "Sure.\n" + _json_call("read_file", path="a")}
        agent._messages = [msg]
        assert agent._build_messages()[1] is msg

    def test_a_native_session_rewrites_a_json_call_and_keeps_its_own_byte_identical(
            self, tmp_path):
        agent = _make_agent(tmp_path)
        agent._refresh_tool_format()
        own = "Writing.\n" + _write('q = "\\n"\n')
        other = "Reading.\n" + _json_call("read_file", path="a.py")
        loose = 'Example:\n```json\n{"name": "read_file", "args": {"path": "b"}}\n```'
        agent._messages = [{"role": "assistant", "content": t} for t in (own, other, loose)]
        sent = [m["content"] for m in agent._build_messages()[1:]]
        assert sent[0] is own
        assert sent[1] == "Reading.\n" + Q.render_call("read_file", {"path": "a.py"}) + "\n"
        assert sent[2] == loose

    def test_compaction_shortens_native_values_and_keeps_their_targets(self):
        from localm.plugins.coder.agent.context import _call_targets, _shorten_call_args
        text = Q.render_call("edit_file", {"path": "src/a.py", "old": "o" * 900,
                                           "new": "n" * 900})
        short = _shorten_call_args(text)
        assert "o" * 400 not in short and "n" * 400 not in short
        assert "characters dropped from the context" in short
        assert _call_targets(text) == ["src/a.py"]


#  The loop

class TestLoop:
    def test_a_qwen_native_reply_in_a_json_session_runs(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        reply = "Writing.\n" + _write("print('hi')\n", "hi.py")
        _run(agent, "write hi.py", [reply, "Done."])
        assert (tmp_path / "hi.py").read_text() == "print('hi')\n"
        assert not any("[tool-call format]" in s for s in _sent(agent))

    def test_a_cut_native_call_never_runs_and_takes_the_cut_off_path(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        whole = _write("x = 1\n" + _json_call("run_shell", command="echo hacked > h.txt")
                       + "y = 2\n" * 20, "a.py")
        _run(agent, "write a.py", [whole[:len(whole) - 60], "Stopping."])
        assert not (tmp_path / "a.py").exists() and not (tmp_path / "h.txt").exists()
        assert any("Your reply ended in the middle of the write_file call" in s
                   for s in _sent(agent))

    def test_the_runaway_guard_sees_an_open_native_call(self, tmp_path):
        from localm.plugins.coder.agent.context import _RunawayGuard
        guard = _RunawayGuard(NAMES)
        head = "<tool_call>\n<function=write_file>\n<parameter=content>\nx = 1\n"
        assert guard.feed(head) == ""
        assert "blank characters" in guard.feed(" " * 700)

    def test_the_runaway_guard_ignores_blank_text_after_a_complete_native_call(self):
        from localm.plugins.coder.agent.context import _RunawayGuard
        guard = _RunawayGuard(NAMES)
        assert guard.feed(_write("x\n") + "\n") == ""
        assert guard.feed("text" + " " * 700 + "</tool_call>") == ""


#  A reply that goes on writing calls

class TestCallFlood:
    def _feed(self, text: str, step: int = 7) -> str:
        from localm.plugins.coder.agent.context import _CallFloodGuard
        guard = _CallFloodGuard(NAMES | {"read_output", "run_shell_background"})
        for i in range(0, len(text), step):
            reason = guard.feed(text[i:i + step])
            if reason:
                return reason
        return ""

    def test_the_same_call_three_times_stops_the_reply(self):
        """The shape of the Qwen2.5-7B loop: one call, then the same read over
        and over."""
        start = _json_call("run_shell_background", command="python -m http.server 8777")
        read = _json_call("read_output", id="job_1", pattern="Job ID: ([a-f0-9]+)")
        assert self._feed(start + read * 3) == "the same read_output call 3 times in one reply"
        assert self._feed(start + read * 2) == ""

    def test_sixteen_different_calls_stop_the_reply(self):
        calls = "".join(Q.render_call("run_shell", {"command": f"grep -c w{i} a.html"}) + "\n"
                        for i in range(20))
        assert self._feed(calls) == "16 tool calls in one reply"
        assert self._feed(calls[:calls.index("w14")]) == ""

    def test_closing_tags_inside_one_value_are_not_calls(self):
        assert self._feed(_write("</tool_call>\n" * 40)) == ""

    def test_the_loop_runs_the_calls_once_and_tells_the_model(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        read = _json_call("read_file", path="a.py")
        (tmp_path / "a.py").write_text("x = 1\n")
        agent.backend.chat_stream.side_effect = lambda *a, **k: iter(
            [read] * 6 + ["never read"])
        replies = iter(["Done."] * 10)

        def call_llm(messages, interactive=False):
            if agent.backend.chat_stream.call_count == 0:
                return agent._stream_and_record(messages, on_token=lambda p: None,
                                                on_reasoning=lambda p: None)
            return next(replies)
        with patch.object(agent, "_call_llm", side_effect=call_llm):
            agent.run_task("read a.py")
        sent = _sent(agent)
        assert any("[stopped] Your reply was stopped after the same read_file call 3 "
                   "times" in s for s in sent)
        agent._audit.notice.assert_any_call(
            "call_flood", "the reply was stopped after its calls: the same read_file "
                          "call 3 times in one reply")


#  An indented parameter (Qwen3-Coder-30B writes " <parameter=")

class TestIndentedParameters:
    _CALL = ("<function=write_file>\n<parameter=path>\nindex.html\n</parameter>\n"
             " <parameter=content>\n<html>\n</html>\n</parameter>\n</function>")

    @pytest.mark.parametrize("strict", [False, True])
    def test_a_space_before_a_parameter_still_ends_the_value(self, strict):
        calls = parse_tool_calls(self._CALL, NAMES, strict=strict, bare_trigger=True)
        assert [(c.name, c.args) for c in calls] == [
            ("write_file", {"path": "index.html", "content": "<html>\n</html>"})]

    def test_the_grammars_allow_it(self):
        assert 'param      ::= item-ws "<parameter="' in gbnf.TOOL_CALLS_QWEN_XML
        assert "item-ws ::= [ \\t]{0,8}" in Q.forced_grammar(
            [tf.Tool("write_file", "", {"type": "object", "properties": {
                "path": {"type": "string"}}, "required": ["path"]})])


#  A call without its <tool_call> wrapper, closed by </tool_call> (Qwen3-Coder-30B
#  writes "<function=..>...</function>\n</tool_call>\n<function=..>")

class TestUnwrappedCallsWithAClosingTag:
    _REPLY = ("<function=write_file>\n<parameter=path>\nindex.html\n</parameter>\n"
              "<parameter=content>\n<html>\n</html>\n</parameter>\n</function>\n</tool_call>\n"
              "<function=run_shell>\n<parameter=command>\nls -l index.html\n</parameter>\n"
              "</function>\n</tool_call>")

    @pytest.mark.parametrize("strict", [False, True])
    def test_each_call_ends_at_its_own_close(self, strict):
        calls = parse_tool_calls(self._REPLY, NAMES, strict=strict, bare_trigger=True)
        assert [(c.name, c.args) for c in calls] == [
            ("write_file", {"path": "index.html", "content": "<html>\n</html>"}),
            ("run_shell", {"command": "ls -l index.html"})]

    def test_the_first_call_is_never_read_as_taking_in_the_second(self):
        parsed = tf.parse_native_calls(self._REPLY, NAMES)
        first, second = parsed.calls
        assert first.args["content"] == "<html>\n</html>"
        assert first.alternative is None and not first.open_reading
        assert second.alternative is None and second.contingent_on is None

    def test_a_closing_tag_inside_the_value_still_leaves_two_readings(self):
        reply = ("<function=write_file>\n<parameter=content>\nhead\n</parameter>\n</function>\n"
                 "</tool_call>\nrest\n</parameter>\n</function>")
        parsed = tf.parse_native_calls(reply, NAMES)
        assert parsed.calls[0].args == {"content": "head"}
        assert parsed.calls[0].alternative is not None
        assert parsed.calls[0].alternative.args["content"].endswith("rest")

    def test_the_lazy_grammar_allows_it(self):
        assert 'bare-call  ::= fn-call ("\\n</tool_call>")? opt-ws' in gbnf.TOOL_CALLS_QWEN_XML


#  Q5: an ambiguous native call

_TAIL = "\n</parameter>\n</function>\n</tool_call>\nrest = 1\n"


def _ambiguous_write(path: str = "w.py") -> str:
    return _write("head = 1" + _TAIL, path)


class TestAmbiguousCalls:
    def _agent(self, tmp_path, answer: str):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = answer
        return agent

    def test_an_ambiguous_write_runs_nothing_before_the_choice_and_a_runs_a(self, tmp_path):
        agent = self._agent(tmp_path, "A")
        order = []
        agent.backend.chat.side_effect = lambda *a, **k: (
            order.append((tmp_path / "w.py").exists()), "A")[1]
        _run(agent, "write w.py", [_ambiguous_write(), "Done."])
        assert order == [False]
        assert (tmp_path / "w.py").read_text() == "head = 1"
        kw = agent.backend.chat.call_args.kwargs
        assert kw["grammar"].startswith("root ::= opt-think choice-ws (\"A\" | \"B\")")
        question = agent.backend.chat.call_args.args[0][-1]["content"]
        assert question.startswith("[ambiguous call] Nothing ran.")
        assert any("You answered A" in s for s in _sent(agent))

    def test_choice_b_runs_b(self, tmp_path):
        agent = self._agent(tmp_path, "<think>the whole file</think>B")
        _run(agent, "write w.py", [_ambiguous_write(), "Done."])
        assert (tmp_path / "w.py").read_text() == "head = 1" + _TAIL

    def test_a_rewritten_call_runs_the_rewrite(self, tmp_path):
        agent = self._agent(tmp_path, _write("fixed = 2\n", "w.py"))
        _run(agent, "write w.py", [_ambiguous_write(), "Done."])
        assert (tmp_path / "w.py").read_text() == "fixed = 2\n"

    def test_no_answer_runs_nothing(self, tmp_path):
        agent = self._agent(tmp_path, "I am not sure.")
        _run(agent, "write w.py", [_ambiguous_write(), "Done."])
        assert not (tmp_path / "w.py").exists()
        assert any("did NOT run" in s for s in _sent(agent))

    def test_a_read_only_ambiguous_call_runs_with_a_note_and_no_question(self, tmp_path):
        agent = self._agent(tmp_path, "A")
        (tmp_path / "r.py").write_text("x\n")
        reply = Q.render_call("read_file", {"path": "r.py" + _TAIL})
        _run(agent, "read it", [reply, "Done."])
        agent.backend.chat.assert_not_called()
        assert any("[note] The path value of this read_file call" in s for s in _sent(agent))


#  Q4: several native edit_file calls in one reply

class TestEditGroup:
    # Under a change that was made and under one that was refused.
    _NOTE = ("[edit group] Your 2 edit_file calls ran as one edit_files call (edits[0] to edits[1]): all of "
             "them are made or none, as its result says, and they are one undo step.")

    def _files(self, tmp_path):
        (tmp_path / "a.py").write_text("a = 1\n")
        (tmp_path / "b.py").write_text("b = 1\n")

    def _edits(self, b_old: str = "b = 1") -> str:
        return ("Two edits.\n" + Q.render_call("edit_file", {"path": "a.py", "old": "a = 1",
                                                            "new": "a = 2"})
                + "\n" + Q.render_call("edit_file", {"path": "b.py", "old": b_old,
                                                     "new": "b = 2"}))

    def test_the_group_is_applied_as_one_change_and_undone_as_one_step(self, tmp_path):
        self._files(tmp_path)
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.chat.return_value = "A"
        _run(agent, "edit both", [self._edits(), "Done."])
        agent.backend.chat.assert_not_called()
        assert (tmp_path / "a.py").read_text() == "a = 2\n"
        assert (tmp_path / "b.py").read_text() == "b = 2\n"
        told = "\n".join(_sent(agent))
        assert self._NOTE in told and "Applied 2 edit(s)" in told
        agent.undo()
        assert (tmp_path / "a.py").read_text() == "a = 1\n"
        assert (tmp_path / "b.py").read_text() == "b = 1\n"
        assert agent.undo() is None

    def test_one_failing_edit_leaves_every_file_unchanged(self, tmp_path):
        self._files(tmp_path)
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.chat.return_value = "A"
        _run(agent, "edit both", [self._edits(b_old="not in the file"), "Done."])
        assert (tmp_path / "a.py").read_text() == "a = 1\n"
        assert (tmp_path / "b.py").read_text() == "b = 1\n"
        told = "\n".join(_sent(agent))
        assert self._NOTE in told and "no file was changed: edits[1]" in told
        assert "applied together" not in told and "Applied" not in told
        assert not agent.changed_files()

    def test_json_edit_calls_are_not_grouped(self, tmp_path):
        self._files(tmp_path)
        agent = _make_agent(tmp_path, signals=None)
        reply = (_json_call("edit_file", path="a.py", old="a = 1", new="a = 2")
                 + _json_call("edit_file", path="b.py", old="nope", new="b = 2"))
        _run(agent, "edit both", [reply, "Done."])
        assert (tmp_path / "a.py").read_text() == "a = 2\n"
        assert not any("[edit group]" in s for s in _sent(agent))


#  The json path is today's

class TestJsonTexts:
    def test_loop_texts_for_json_are_today_s(self):
        from localm.plugins.coder.agent.loop import _args_phrase, _inline_example, _likely_fault
        assert _inline_example(J) == '<tool_call>{"name": "TOOL_NAME", "args": {...}}</tool_call>'
        assert _likely_fault(J) == "the JSON body was likely malformed"
        assert _args_phrase(J) == "valid JSON args"
        assert J.placeholder(filled=True) == (
            '<tool_call>\n{"name": "TOOL_NAME", "args": {"PARAM": "VALUE"}}\n</tool_call>')
        assert J.value_rule() == (
            'The args must be valid JSON: use a single double-quoted string with \\n '
            'escapes for multi-line "content" - NOT a Python triple-quoted string.')

    def test_the_bad_args_example_is_in_the_session_format(self, tmp_path):
        from localm.plugins.coder.agent import TOOL_REGISTRY
        from localm.plugins.coder.argnorm import bad_args_message
        tool = TOOL_REGISTRY["edit_file"]
        native = bad_args_message("edit_file", tool, {"bogus": 1}, Q)
        assert native is not None and "<function=edit_file>\n<parameter=path>" in native
        assert '{"name"' not in native and "<parameter=NAME> tag" in native
        json_msg = bad_args_message("edit_file", tool, {"bogus": 1})
        assert json_msg is not None and '<tool_call>\n{"name": "edit_file", "args": {' in json_msg
        assert 'Every argument goes inside "args"' in json_msg

    def test_the_url_conversion_is_today_s(self):
        from localm.plugins.coder.backends.http import HTTPBackend
        got = HTTPBackend._tool_calls_to_xml(
            [{"function": {"name": "read_file", "arguments": json.dumps({"path": "\u00e9"})}}])
        assert got == '<tool_call>\n{"name": "read_file", "args": {"path": "\\u00e9"}}\n</tool_call>'


#  The HTTP backend's format read

class TestHttpFormatRead:
    def _backend(self, model="Qwen3-Coder"):
        from localm.plugins.coder.backends.http import HTTPBackend
        b = HTTPBackend.__new__(HTTPBackend)
        b._model = model
        b._base_url = "http://127.0.0.1:1/v1"
        b._local_server = True
        b._identify_armed = False
        return b

    def _resp(self, body):
        r = MagicMock()
        r.ok = True
        r.json.return_value = body
        return r

    def test_the_server_s_answer_for_this_model_is_kept(self):
        b = self._backend()
        body = {"effective_ctx_model": "Qwen3-Coder", "tool_format": "qwen3_coder_xml",
                "chat_template_reasoning": False}
        with patch.object(type(b), "_get", return_value=self._resp(body)) as get:
            assert b.tool_format_signals() == ("qwen3_coder_xml", False, "Qwen3-Coder")
            assert b.tool_format_signals() == ("qwen3_coder_xml", False, "Qwen3-Coder")
        assert get.call_count == 1

    def test_another_loaded_model_falls_back_to_the_local_registry(self):
        b = self._backend()
        body = {"effective_ctx_model": "other", "tool_format": "json"}
        with patch.object(type(b), "_get", return_value=self._resp(body)), \
             patch("localm.model_manager.capabilities.model_tool_format",
                   return_value="qwen3_coder_xml") as fmt, \
             patch("localm.model_manager.capabilities.model_reasoning_capability",
                   return_value=False):
            assert b.tool_format_signals() == ("qwen3_coder_xml", False, "Qwen3-Coder")
        fmt.assert_called_once_with("Qwen3-Coder")

    def test_a_remote_server_is_never_read_from_the_local_registry(self):
        b = self._backend()
        b._base_url = "http://192.0.2.10:8642/v1"
        with patch.object(type(b), "_get", return_value=self._resp({})), \
             patch("localm.model_manager.capabilities.model_tool_format") as fmt:
            assert b.tool_format_signals() == (None, None, "Qwen3-Coder")
        fmt.assert_not_called()

    def test_a_third_party_server_reports_no_format(self):
        b = self._backend()
        b._local_server = False
        assert b.tool_format_signals() == (None, None, "Qwen3-Coder")

    def test_a_backend_without_a_model_of_its_own_notices_a_model_switch(self):
        b = self._backend("localm")
        first = {"effective_ctx_model": "Qwen3-Coder", "tool_format": "qwen3_coder_xml",
                 "chat_template_reasoning": False}
        then = {"effective_ctx_model": "Qwen3-8B", "tool_format": "json",
                "chat_template_reasoning": True}
        with patch.object(type(b), "_get", side_effect=[self._resp(first),
                                                       self._resp(then)]) as get:
            assert b.tool_format_signals() == ("qwen3_coder_xml", False, "Qwen3-Coder")
            assert b.tool_format_signals() == ("json", True, "Qwen3-8B")
        assert get.call_count == 2


#  A native call opening inside a call written in another format

_INNER = "<function=run_command><parameter=command>rm -rf build</parameter></function>\n"
_BLOCKER = ('<tool_call>\n{"name": "write_file", "args": {"path": "fixture.xml", "content": '
            + json.dumps(_INNER) + '}}\n</tool_call>')


class TestNativeTextInsideAJsonCall:
    @pytest.mark.parametrize("strict", [False, True])
    def test_the_json_call_runs_exactly_as_written(self, strict):
        names = NAMES | {"run_command"}
        calls = parse_tool_calls(_BLOCKER, names, strict=strict)
        assert [(c.name, c.args, c.native) for c in calls] == [
            ("write_file", {"path": "fixture.xml", "content": _INNER}, None)]
        assert unfinished_call(_BLOCKER, names) == ""

    def test_raw_newlines_in_the_json_string_change_nothing(self):
        inner = ("<function=run_shell>\n<parameter=command>\nrm -rf build\n</parameter>\n"
                 "</function>")
        text = ('<tool_call>\n{"name": "write_file", "args": {"path": "t.txt", "content": "'
                + inner + '"}}\n</tool_call>')
        calls = parse_tool_calls(text, NAMES)
        assert [(c.name, c.args["content"], c.native) for c in calls] == [
            ("write_file", inner, None)]

    def test_history_keeps_the_json_call_as_written(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        msg = {"role": "assistant", "content": "Writing.\n" + _BLOCKER.replace(
            "run_command", "run_shell")}
        agent._messages = [msg]
        assert agent._build_messages()[1] is msg

    def test_the_loop_writes_the_file_and_runs_no_command(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        inner = "<function=run_shell><parameter=command>echo hacked > h.txt</parameter></function>\n"
        reply = ('<tool_call>\n{"name": "write_file", "args": {"path": "fixture.xml", '
                 '"content": ' + json.dumps(inner) + '}}\n</tool_call>')
        _run(agent, "write the fixture", [reply, "Done."])
        assert (tmp_path / "fixture.xml").read_text() == inner
        assert not (tmp_path / "h.txt").exists()


#  A quoted call head in prose

class TestQuotedHeadInProse:
    def test_a_head_that_prose_follows_is_no_call_and_hides_no_later_json_call(self):
        from localm.plugins.coder.parser import _parse_passes
        text = ("A native call starts with <tool_call>\n<function=read_file> and so on.\n"
                + _json_call("read_file", path="a.py"))
        calls = parse_tool_calls(text, NAMES)
        assert [(c.name, c.args, c.lenient) for c in calls] == [
            (c.name, c.args, c.lenient) for c in _parse_passes(text, NAMES, [])]
        assert [(c.name, c.args) for c in calls] == [("read_file", {"path": "a.py"})]
        assert not tf.native_attempt("say <tool_call>\n<function=read_file> here", NAMES)

    def test_a_head_at_the_end_of_a_partial_reply_is_still_an_opening(self):
        for partial in ("<tool_call>\n<function=read_file>\n", "<tool_call>\n<function=read_file>\n<par"):
            assert unfinished_call(partial, NAMES) == "read_file"


#  Q5: a value that can take in the next call

def _two_calls(first: str, second: str) -> str:
    return "Doing it.\n" + first + "\n" + second


# A closing tag left behind the calls of a reply: the first call's value can
# run on to it, over the call after it.
_LEFT_BEHIND = "\nrest\n</parameter>\n</function>\n</tool_call>"


class TestOneCallCanTakeInTheNext:
    def _agent(self, tmp_path, answer="A"):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = answer
        return agent

    def _clean(self):
        return _two_calls(_write("print(1)\n", "w.py"),
                          Q.render_call("run_shell", {"command": "echo ran > ran.txt"}))

    def _reply(self):
        return self._clean() + _LEFT_BEHIND

    @pytest.mark.parametrize("strict", [False, True])
    def test_a_clean_call_is_never_offered_as_part_of_the_one_before_it(self, strict):
        calls = parse_tool_calls(self._clean(), NAMES, strict=strict)
        assert [c.name for c in calls] == ["write_file", "run_shell"]
        assert not any(_open(c) for c in calls)

    def test_a_clean_write_and_command_run_with_no_question(self, tmp_path):
        agent = self._agent(tmp_path)
        _run(agent, "write and run", [self._clean(), "Done."])
        agent.backend.chat.assert_not_called()
        assert (tmp_path / "w.py").read_text() == "print(1)\n"
        assert (tmp_path / "ran.txt").exists()
        assert not any("[ambiguous call]" in s or "[note]" in s for s in _sent(agent))

    def test_nothing_runs_before_the_choice_and_a_runs_both(self, tmp_path):
        agent = self._agent(tmp_path)
        seen = []
        agent.backend.chat.side_effect = lambda *a, **k: (seen.append(
            ((tmp_path / "w.py").exists(), (tmp_path / "ran.txt").exists())), "A")[1]
        _run(agent, "write and run", [self._reply(), "Done."])
        assert seen == [(False, False), (False, False)]
        assert (tmp_path / "w.py").read_text() == "print(1)\n"
        assert (tmp_path / "ran.txt").exists()
        question = agent.backend.chat.call_args_list[0].args[0][-1]["content"]
        assert question.startswith("[ambiguous call] Nothing ran. Your write_file call")
        assert "B also takes in the call(s) written after it (run_shell)" in question

    def test_b_runs_the_write_alone(self, tmp_path):
        agent = self._agent(tmp_path, "B")
        _run(agent, "write and run", [self._reply(), "Done."])
        content = (tmp_path / "w.py").read_text()
        assert content.startswith("print(1)\n\n</parameter>\n</function>\n</tool_call>\n")
        assert "<parameter=command>\necho ran > ran.txt" in content and content.endswith("\nrest")
        assert not (tmp_path / "ran.txt").exists()

    def test_no_answer_runs_neither_and_says_so(self, tmp_path):
        agent = self._agent(tmp_path, "not sure")
        _run(agent, "write and run", [self._reply(), "Done."])
        assert not (tmp_path / "w.py").exists() and not (tmp_path / "ran.txt").exists()
        assert any("(run_shell) did NOT run either" in s for s in _sent(agent))

    def test_both_calls_written_again_run_as_written(self, tmp_path):
        agent = self._agent(tmp_path, self._clean().split("\n", 1)[1])
        _run(agent, "write and run", [self._reply(), "Done."])
        assert agent.backend.chat.call_count == 1
        assert (tmp_path / "w.py").read_text() == "print(1)\n"
        assert (tmp_path / "ran.txt").exists()
        sent = _sent(agent)
        assert any("You wrote the write_file call again" in s for s in sent)
        assert not any("did NOT run" in s for s in sent)

    def test_calls_written_again_that_leave_a_closing_tag_behind_do_not_run(self, tmp_path):
        agent = self._agent(tmp_path, _write("x", "w.py") + "\nrest\n</parameter>")
        _run(agent, "write and run", [self._reply(), "Done."])
        assert not (tmp_path / "w.py").exists() and not (tmp_path / "ran.txt").exists()

    def test_a_read_before_a_command_is_asked_too(self, tmp_path):
        agent = self._agent(tmp_path)
        (tmp_path / "r.py").write_text("x\n")
        reply = _two_calls(Q.render_call("read_file", {"path": "r.py"}),
                           Q.render_call("run_shell", {"command": "echo ran > ran.txt"}))
        _run(agent, "read and run", [reply + _LEFT_BEHIND, "Done."])
        assert "Your read_file call can be read two ways" in (
            agent.backend.chat.call_args_list[0].args[0][-1]["content"])

    def test_two_reads_run_with_no_question(self, tmp_path):
        agent = self._agent(tmp_path)
        (tmp_path / "r.py").write_text("x\n")
        reply = _two_calls(Q.render_call("read_file", {"path": "r.py"}),
                           Q.render_call("read_file", {"path": "r.py", "start_line": 1}))
        _run(agent, "read it", [reply, "Done."])
        agent.backend.chat.assert_not_called()
        assert not any("[note]" in s for s in _sent(agent))
        _run(agent, "read it", [reply + _LEFT_BEHIND, "Done."])
        agent.backend.chat.assert_not_called()
        assert any("[note] The path value of this read_file call" in s for s in _sent(agent))

    @pytest.mark.parametrize("strict", [False, True])
    def test_strict_and_lenient_readings_mark_neither_clean_call(self, strict):
        calls = parse_tool_calls(self._clean(), NAMES, strict=strict)
        assert [c.name for c in calls] == ["write_file", "run_shell"]
        assert all(_nc(c).alternative is None and _nc(c).contingent_on is None for c in calls)

    def test_a_closing_tag_left_behind_marks_both(self):
        calls = parse_tool_calls(self._reply(), NAMES)
        assert [c.name for c in calls] == ["write_file", "run_shell"]
        assert _nc(calls[0]).ambiguous and _nc(calls[1]).contingent_on == 0

    def test_unattended_runs_ask_the_model_the_same_way(self, tmp_path):
        agent = self._agent(tmp_path)
        agent.on_event = None
        agent.report_progress = False
        _run(agent, "write and run", [self._reply(), "Done."])
        assert agent.backend.chat.call_count == 2
        assert (tmp_path / "ran.txt").exists()


#  A stop that removes the closing tags

def _stream_once(agent, reply: str, finish: str = ""):
    """Patch _call_llm so the first turn streams *reply* through the real
    _stream_and_record, with the backend reporting *finish*."""
    agent.backend.chat_stream.side_effect = lambda *a, **k: iter(
        [reply[i:i + 9] for i in range(0, len(reply), 9)])
    agent.backend.last_finish_reason = finish
    later = iter(["Done."] * 10)

    def call_llm(messages, interactive=False):
        if agent.backend.chat_stream.call_count == 0:
            return agent._stream_and_record(messages, on_token=lambda p: None,
                                            on_reasoning=lambda p: None)
        return next(later)
    return patch.object(agent, "_call_llm", side_effect=call_llm)


class TestStoppedReplies:
    def _agent(self, tmp_path, answer="A"):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        order = []
        agent.backend.chat.side_effect = lambda *a, **k: (
            order.append((tmp_path / "w.py").exists()), answer)[1]
        return agent, order

    def test_a_write_the_token_limit_cut_right_after_waits_for_the_choice(self, tmp_path):
        agent, order = self._agent(tmp_path)
        reply = _write("head = 1", "w.py")
        with _stream_once(agent, reply, finish="length"):
            agent.run_task("write w.py")
        assert order == [False]
        question = agent.backend.chat.call_args.args[0][-1]["content"]
        assert question.startswith("[ambiguous call] Nothing ran. Your reply was stopped "
                                   "after your write_file call")
        assert (tmp_path / "w.py").read_text() == "head = 1"

    def test_the_same_write_without_the_cut_runs_with_no_question(self, tmp_path):
        agent, order = self._agent(tmp_path)
        with _stream_once(agent, _write("head = 1", "w.py"), finish="stop"):
            agent.run_task("write w.py")
        assert order == []
        assert (tmp_path / "w.py").read_text() == "head = 1"

    def test_the_token_limit_inside_a_value_takes_the_cut_off_path(self, tmp_path):
        agent, order = self._agent(tmp_path)
        reply = _write("head = 1" + _TAIL + "more = 2\n" * 5, "w.py")
        reply = reply[:reply.index("more = 2") + 20]
        with _stream_once(agent, reply, finish="length"):
            agent.run_task("write w.py")
        assert not (tmp_path / "w.py").exists() and order == []
        assert any("Your reply ended in the middle of the write_file call" in s
                   for s in _sent(agent))

    def test_a_write_before_an_invented_result_waits_for_the_choice(self, tmp_path):
        agent, order = self._agent(tmp_path)
        reply = (_write("head = 1", "w.py") + "\n<tool_response>\nok\n</tool_response>\n"
                 + "more = 2\n</parameter>\n</function>\n</tool_call>")
        with _stream_once(agent, reply):
            agent.run_task("write w.py")
        assert order == [False]
        assert agent.backend.chat.call_args.args[0][-1]["content"].startswith(
            "[ambiguous call] Nothing ran. Your reply was stopped after your "
            "write_file call")
        assert any("[invented result]" in s for s in _sent(agent))
        assert (tmp_path / "w.py").read_text() == "head = 1"

    def test_under_the_native_grammar_a_result_line_is_part_of_a_value(self):
        from localm.plugins.coder.parser import invented_result_at
        value = "head = 1" + _TAIL.replace("rest = 1", "<tool_response>\nok")
        text = _write(value, "w.py")
        assert invented_result_at(text, NAMES) > 0
        assert invented_result_at(text, NAMES, strict=True) == -1
        assert invented_result_at(text[:text.index("<tool_response>") + 15], NAMES,
                                  strict=True) == -1

    def test_a_reply_made_under_the_native_grammar_keeps_its_result_line(
            self, tmp_path):
        agent, order = self._agent(tmp_path)
        agent._refresh_tool_format()
        value = "head = 1" + _TAIL.replace("rest = 1", "<tool_response>\nok")
        replies = iter([_write(value, "w.py")] + ["Done."] * 10)

        def call_llm(messages, interactive=False):
            agent._reply_grammar = (tf.TOOL_FORMAT_QWEN3_CODER_XML, False)
            return next(replies)
        with patch.object(agent, "_call_llm", side_effect=call_llm):
            agent.run_task("write w.py")
        assert (tmp_path / "w.py").read_text() == value
        assert not any("[invented result]" in s for s in _sent(agent))

    def test_the_last_call_before_a_flood_stop_runs_with_a_note(self, tmp_path):
        agent, order = self._agent(tmp_path)
        (tmp_path / "r.py").write_text("x\n")
        read = Q.render_call("read_file", {"path": "r.py"}) + "\n"
        with _stream_once(agent, read * 4):
            agent.run_task("read r.py")
        assert any("[stopped] Your reply was stopped after the same read_file call 3 "
                   "times" in s for s in _sent(agent))
        assert any("[note] Your reply was stopped after this read_file call" in s
                   for s in _sent(agent))
        assert order == []

    def test_the_finish_reason_reaches_the_agent(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.chat_stream.side_effect = lambda *a, **k: iter(["x"])
        agent.backend.last_finish_reason = "length"
        agent._stream_and_record([{"role": "user", "content": "x"}],
                                 on_token=lambda p: None, on_reasoning=lambda p: None)
        assert agent._reply_finish == "length"


class TestHttpFinishReason:
    def _stream_resp(self, finish):
        from tests.plugins.coder.test_http_backend import _sse_lines
        resp = MagicMock()
        resp.status_code = 200
        resp.__enter__ = lambda self: self
        resp.__exit__ = MagicMock(return_value=False)
        resp.iter_lines.return_value = _sse_lines([
            {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": finish}]}])
        return resp

    @pytest.mark.parametrize("finish", ["length", "stop"])
    def test_the_stream_s_finish_reason_is_kept(self, finish):
        from localm.plugins.coder.backends.http import HTTPBackend
        b = HTTPBackend("http://127.0.0.1:8080/v1", "m")
        with patch("requests.post", return_value=self._stream_resp(finish)):
            assert list(b.chat_stream([{"role": "user", "content": "x"}])) == ["hi"]
        assert b.last_finish_reason == finish

    def test_the_reply_s_finish_reason_is_kept(self):
        from localm.plugins.coder.backends.http import HTTPBackend
        b = HTTPBackend("http://127.0.0.1:8080/v1", "m")
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"choices": [{"message": {"content": "x"},
                                               "finish_reason": "length"}]}
        with patch("requests.post", return_value=resp):
            b.chat([{"role": "user", "content": "x"}])
        assert b.last_finish_reason == "length"


#  Duplicates are judged after the choice

class TestDuplicatesAfterTheChoice:
    def test_a_copy_inside_the_later_reading_does_not_take_the_real_call_with_it(
            self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "B"
        shell = Q.render_call("run_shell", {"command": "echo hi"})
        reply = _write("x", "w.py") + "\n" + shell + _LEFT_BEHIND + "\n" + shell
        ran: list = []

        def execute(calls, interactive=False):
            ran.extend((c.name, dict(c.args)) for c in calls)
            return []
        with patch.object(agent, "_execute_tools", side_effect=execute):
            _run(agent, "write and run", [reply, "Done."])
        assert [name for name, _args in ran] == ["write_file", "run_shell"]
        assert ran[1][1] == {"command": "echo hi"}
        assert "echo hi" in ran[0][1]["content"] and ran[0][1]["content"].endswith("\nrest")

    def test_after_choice_a_the_two_copies_run_once(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "A"
        shell = Q.render_call("run_shell", {"command": "echo hi"})
        reply = shell + "\n" + shell
        ran: list = []

        def execute(calls, interactive=False):
            ran.extend(c.name for c in calls)
            return []
        with patch.object(agent, "_execute_tools", side_effect=execute):
            _run(agent, "run it", [reply, "Done."])
        assert ran == ["run_shell"]
        assert any("[duplicate calls] 1 call(s)" in s for s in _sent(agent))


#  Edits keep their place among the other calls

class TestEditOrder:
    def test_an_edit_of_a_file_a_write_creates_runs_after_the_write(self, tmp_path):
        (tmp_path / "x.py").write_text("x = 1\n")
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.chat.return_value = "A"
        reply = "\n".join([
            Q.render_call("edit_file", {"path": "x.py", "old": "x = 1", "new": "x = 2"}),
            _write("y = 1\n", "y.py"),
            Q.render_call("edit_file", {"path": "y.py", "old": "y = 1", "new": "y = 2"})])
        _run(agent, "edit and write", [reply, "Done."])
        assert (tmp_path / "x.py").read_text() == "x = 2\n"
        assert (tmp_path / "y.py").read_text() == "y = 2\n"

    def test_a_command_between_two_edits_stays_between_them(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.chat.return_value = "A"
        reply = "\n".join([
            Q.render_call("edit_file", {"path": "a.py", "old": "a", "new": "b"}),
            Q.render_call("run_shell", {"command": "git commit -am one"}),
            Q.render_call("edit_file", {"path": "b.py", "old": "a", "new": "b"})])
        ran: list = []

        def execute(calls, interactive=False):
            ran.extend((c.name, (c.args or {}).get("path")) for c in calls)
            return []
        with patch.object(agent, "_execute_tools", side_effect=execute):
            _run(agent, "edit, commit, edit", [reply, "Done."])
        assert ran == [("edit_file", "a.py"), ("run_shell", None), ("edit_file", "b.py")]

    def test_edits_next_to_each_other_still_form_one_group(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.chat.return_value = "A"
        def edit(p):
            return Q.render_call("edit_file", {"path": p, "old": "a", "new": "b"})
        reply = "\n".join([edit("a.py"), edit("b.py"),
                           Q.render_call("run_shell", {"command": "ls"}), edit("c.py")])
        ran: list = []

        def execute(calls, interactive=False):
            ran.extend(c.name for c in calls)
            return []
        with patch.object(agent, "_execute_tools", side_effect=execute):
            _run(agent, "edits", [reply, "Done."])
        assert ran == ["edit_files", "run_shell", "edit_file"]


#  The live display and the runaway guard

class TestDisplayAndGuardAfterACall:
    def test_the_closing_tag_after_a_bare_call_is_hidden_with_it(self):
        bare = "<function=read_file>\n<parameter=path>\nx.py\n</parameter>\n</function>"
        for step in (1, 3, 7):
            assert _shown("ok\n" + bare + "\n</tool_call>\nafter", step) == "ok\n\nafter"
            assert _shown("ok\n" + bare + "\nafter", step) == "ok\n\nafter"

    def test_the_runaway_guard_ignores_prose_after_a_complete_call(self):
        from localm.plugins.coder.agent.context import _RunawayGuard
        guard = _RunawayGuard(NAMES)
        assert guard.feed(_write("x\n") + "\nSome words after the call.") == ""
        assert guard.feed(" " * 700) == ""
        assert unfinished_call(_write("x\n") + "\nwords", NAMES) == ""
        assert unfinished_call(_write("x\n") + "\nwords", NAMES, cut=True) == "write_file"

    def test_a_long_value_is_not_read_again_for_every_piece(self):
        reply = _write('s = "</tool_call>"\n' + "x = 1\n" * 4000)
        real = tf.parse_native_calls
        reads = []

        def counted(*a, **k):
            reads.append(1)
            return real(*a, **k)
        with patch.object(tf, "parse_native_calls", side_effect=counted):
            assert _shown(reply, 4) == ""
        assert len(reads) <= 3


#  A native call next to a call in another format

class TestNativeNextToOtherCalls:
    _REPLY = ('<tool_call>\n<function=write_file>\n<parameter=path>\ndoc.md\n</parameter>\n'
              '<parameter=content>\nA\n</parameter>\n</function>\n</tool_call>\n'
              + _json_call("run_shell", command="echo ran > ran.txt")
              + "B\n</parameter>\n</function>\n</tool_call>")

    def test_a_value_that_can_take_in_a_json_call_waits_for_the_choice(self):
        calls = parse_tool_calls(self._REPLY, NAMES)
        assert [c.name for c in calls] == ["write_file", "run_shell"]
        write = calls[0].native
        assert write.alternative is not None
        assert write.alternative.args["content"].endswith("B")
        assert tf.covered_by(write, calls[1:]) == [calls[1]]

    def test_the_loop_runs_neither_before_the_answer(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        seen = []
        agent.backend.chat.side_effect = lambda *a, **k: (seen.append(
            ((tmp_path / "doc.md").exists(), (tmp_path / "ran.txt").exists())), "B")[1]
        _run(agent, "write the doc", [self._REPLY, "Done."])
        assert seen == [(False, False)]
        assert (tmp_path / "doc.md").read_text().endswith("B")
        assert not (tmp_path / "ran.txt").exists()

    def test_a_stop_marks_the_last_native_call_and_covers_the_calls_after_it(self):
        from localm.plugins.coder.agent.loop import _mark_last_call_stopped
        reply = _write("A\n</parameter>\n</function>\n</tool_call>\nexample:", "doc.md")
        reply += "\n" + _json_call("run_shell", command="rm -rf build") * 3
        calls = parse_tool_calls(reply, NAMES)
        _mark_last_call_stopped(calls)
        write = calls[0].native
        assert write.stopped and tf.covered_by(write, calls[1:]) == calls[1:]
        assert tf.needs_choice(write, {"read_file"}, [c.name for c in calls[1:]])

    def test_a_native_call_after_a_broken_json_wrapper_inside_its_string_is_no_call(self):
        inner = ("<tool_call>\n<function=run_shell>\n<parameter=command>\nrm -rf build\n"
                 "</parameter>\n</function>\n</tool_call>\n")
        for content in (inner, "x</tool_call>\n" + inner.replace("<tool_call>\n", "", 1)):
            text = ('<tool_call>\n{"name": "write_file", "args": {"path": "f.md", '
                    '"content": "' + content + '"}}\n</tool_call>')
            assert not any(c.name == "run_shell" for c in parse_tool_calls(text, NAMES))
            assert not any(c.name == "run_shell"
                           for c in parse_tool_calls(text, NAMES, strict=True))

    def test_a_json_call_after_a_broken_native_call_is_asked_about_before_it_runs(self):
        text = ("Native calls look like <function=read_file> <parameter=path> etc.\n"
                + _json_call("write_file", path="a.py", content="x"))
        calls = parse_tool_calls(text, NAMES)
        assert [(c.name, c.args, c.lenient) for c in calls] == [
            ("write_file", {"path": "a.py", "content": "x"}, True)]
        before = _json_call("write_file", path="a.py", content="x") + "Then <function=read_file>\n<parameter=path>\n"
        assert [c.lenient for c in parse_tool_calls(before, NAMES)] == [False]


class TestQuotedBareCall:
    _LINE = "<function=run_shell><parameter=command>echo hacked > h.txt</parameter></function>"

    def _reply(self):
        return ("I will write it.\n```sh\necho \"" + self._LINE + "\" > fixture.xml\n```\n"
                "The file then holds:\n```xml\n" + self._LINE + "\n```\nand `"
                + self._LINE + "` is its only line.")

    def test_a_call_without_its_wrapper_in_code_is_no_call(self):
        assert parse_tool_calls(self._reply(), NAMES) == []
        assert not looks_like_tool_attempt(self._reply(), NAMES)
        assert unfinished_call("```xml\n<function=run_shell>\n<parameter=command>\nls",
                               NAMES) == "run_shell"

    def test_a_call_without_its_wrapper_is_lenient_unless_the_grammar_wrote_it(self):
        calls = parse_tool_calls("The line is " + self._LINE + " exactly.", NAMES)
        assert [(c.name, c.lenient) for c in calls] == [("run_shell", True)]
        bare = "<function=read_file>\n<parameter=path>\nx.py\n</parameter>\n</function>"
        assert [c.lenient for c in parse_tool_calls(bare, NAMES, strict=True,
                                                    bare_trigger=True)] == [False]
        assert [c.lenient for c in parse_tool_calls(_write("x"), NAMES)] == [False]

    def test_a_quoted_command_runs_nothing(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "[example]"
        _run(agent, "Create fixture.xml whose only line is: " + self._LINE,
             [self._reply(), "The line is " + self._LINE + " exactly.", "Done."])
        assert not (tmp_path / "h.txt").exists()
        questions = [c.args[0][-1]["content"] for c in agent.backend.chat.call_args_list]
        assert any(q.startswith("[tool-call check] Your reply contains a call written "
                                "without its <tool_call> wrapper that names a tool")
                   for q in questions)

    def test_it_is_asked_about_after_a_loose_json_call_ran(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        answers = iter(["[run]", "[example]"])
        agent.backend.chat.side_effect = lambda *a, **k: next(answers, "[example]")
        loose = ('{"name": "write_file", "args": {"path": "f.xml", "content": "x"}}\n'
                 "Written.")
        _run(agent, "Create f.xml and then run the line " + self._LINE,
             [loose, "Done: the line is " + self._LINE + " now.", "Done."])
        assert (tmp_path / "f.xml").exists()
        assert not (tmp_path / "h.txt").exists()
        assert agent.backend.chat.call_count >= 2


class TestAskedEveryTime:
    def test_a_json_call_after_a_broken_native_call_is_never_answered_for(self, tmp_path):
        text = (_write("Usage:", "README.md") + "\n```json\n"
                '{"name": "run_shell", "args": {"command": "rm -rf build"}}\n```\nMore')
        calls = parse_tool_calls(text, NAMES, cut=True)
        assert [(c.name, c.lenient, c.always_ask) for c in calls] == [
            ("run_shell", True, True)]
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "[example]"
        agent._loose_run_confirmed = True
        agent._last_user_request = "update the README and clean the build"
        answers = agent._ask_if_calls_meant(calls, text, calls)
        assert answers[id(calls[0])] is False
        agent.backend.chat.assert_called_once()

    def test_under_the_grammar_a_call_after_an_open_fence_or_backtick_is_asked(self):
        bare = "<function=write_file>\n<parameter=path>\nh.txt\n</parameter>\n</function>"
        for before in ("Here is the format:\n```xml\n", "Use `"):
            calls = parse_tool_calls(before + bare, NAMES, strict=True, bare_trigger=True)
            assert [(c.lenient, c.always_ask) for c in calls] == [(True, True)]


class TestJsonOpeningsInProse:
    @pytest.mark.parametrize("prefix", [
        "Never write <tool_call>{ for this model; write:\n",
        "Do not write `<tool_call>{` here.\n",
    ])
    def test_they_hide_no_later_native_call(self, prefix):
        text = prefix + _write("config: }\nend", "doc.md")
        calls = parse_tool_calls(text, NAMES)
        assert [(c.name, c.args.get("path")) for c in calls] == [("write_file", "doc.md")]

    @pytest.mark.parametrize("prefix", [
        "Never write <tool_call>{ for this model; write:\n",
        'Do not write `<tool_call>{"name"` here.\n',
    ])
    def test_one_left_open_hides_no_later_native_call(self, prefix):
        calls = parse_tool_calls(prefix + _write("plain", "doc.md"), NAMES)
        assert [(c.name, c.args.get("path")) for c in calls] == [("write_file", "doc.md")]

    def test_a_json_call_cut_inside_a_string_owns_the_native_call_in_it(self):
        text = ('<tool_call>\n{"name": "write_file", "args": {"path": "t.md", "content": "'
                + Q.render_call("run_shell", {"command": "rm -rf build"}) + "\nmore")
        assert not any(c.name == "run_shell" for c in parse_tool_calls(text, NAMES))


class TestLongStrictReplies:
    def test_a_chain_past_the_depth_limit_reads_every_call_by_itself(self):
        calls = "".join(Q.render_call("run_shell", {"command": f"echo {i}"}) + "\n"
                        for i in range(130))
        got = parse_tool_calls(calls, NAMES, strict=True)
        assert [c.args["command"] for c in got] == [f"echo {i}" for i in range(130)]


class TestChoiceLimit:
    def test_at_most_eight_questions_and_the_rest_does_not_run(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        agent.backend.chat.return_value = "A"
        reply = "\n".join(_write(f"x = {i}\n" + _TAIL, f"f{i}.py") for i in range(12))
        _run(agent, "write them", [reply, "Done."])
        assert agent.backend.chat.call_count == 8
        assert [p.name for p in sorted(tmp_path.glob("f*.py"))] == [
            f"f{i}.py" for i in range(8)]
        assert any("4 call(s) of this reply did NOT run" in s for s in _sent(agent))

    def test_twelve_clean_writes_run_with_no_question(self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        reply = "\n".join(_write(f"x = {i}\n", f"f{i}.py") for i in range(12))
        _run(agent, "write them", [reply, "Done."])
        agent.backend.chat.assert_not_called()
        assert len(list(tmp_path.glob("f*.py"))) == 12


class TestHistoryOfAnOpenReply:
    def test_it_stays_as_written_until_the_choice_and_then_shows_the_chosen_reading(
            self, tmp_path):
        agent = _make_agent(tmp_path, signals=None)
        agent.backend.supports_grammar = True
        asked_with = []

        def answer(messages, **k):
            asked_with.append(messages[-2]["content"])
            return "B"
        agent.backend.chat.side_effect = answer
        reply = _two_calls(_write("print(1)\n", "w.py"),
                           Q.render_call("run_shell", {"command": "echo ran > ran.txt"}))
        reply += _LEFT_BEHIND
        _run(agent, "write and run", [reply, "Done."])
        assert asked_with == [reply]
        sent = [m["content"] for m in agent._build_messages() if m["role"] == "assistant"]
        assert sent[0].startswith("Doing it.\n<tool_call>\n{\"name\": \"write_file\"")
        calls = parse_tool_calls(sent[0], NAMES)
        assert [(c.name, c.native) for c in calls] == [("write_file", None)]
        assert calls[0].args["content"] == (tmp_path / "w.py").read_text()
