# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder runs in the session's tool-call format (``tool_formats``): the
prompt, the grammars, the parser, the stream hider, the history sent back, an
ambiguous native call (the model chooses A, B or a rewrite before a write runs)
and a group of native edit_file calls (applied all or none, one undo step).
A model of a family that has not passed the native measurement stays on json,
and the json path stays what it was."""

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


@pytest.fixture
def native_family(monkeypatch):
    """The Qwen3-Coder family has passed the native measurement."""
    monkeypatch.setitem(tf.NATIVE_PASSED_FAMILIES, "qwen3-coder", tf.BATCH_BOTH)


def _run(agent, task: str, replies: list[str]) -> str:
    it = itertools.chain(replies, itertools.repeat("Done."))
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
        return agent.run_task(task)


def _sent(agent) -> list[str]:
    return [str(m.get("content", "")) for m in agent._messages if m.get("role") == "user"]


#  Q1: the format a session runs in

class TestFamilyGate:
    def test_a_native_template_of_a_family_that_has_not_passed_stays_json(self):
        r = tf.resolve_tool_format("auto", tf.TOOL_FORMAT_QWEN3_CODER_XML, model=CODER_MODEL)
        assert (r.name, r.source) == ("json", "family")
        assert "qwen3-coder family has not passed" in r.note

    def test_a_family_that_passed_runs_native_with_its_batch_shape(self, monkeypatch):
        monkeypatch.setitem(tf.NATIVE_PASSED_FAMILIES, "qwen3.5", tf.BATCH_EDIT_FILE)
        r = tf.resolve_tool_format("auto", tf.TOOL_FORMAT_QWEN3_CODER_XML,
                                   model="Qwen3.5-9B-Q6_K")
        assert (r.name, r.source, r.batch) == ("qwen3_coder_xml", "template", "edit_file")
        assert tf.get_format(r.name, r.batch).prompt_block("default").count(
            "several edit_file calls") == 1
        assert "edit_files" not in tf.get_format(r.name, r.batch).prompt_block("default")

    def test_a_model_of_no_measured_family_stays_json(self, native_family):
        r = tf.resolve_tool_format("auto", tf.TOOL_FORMAT_QWEN3_CODER_XML, model="my-model")
        assert (r.name, r.source) == ("json", "family")

    def test_json_wins_over_a_passed_family(self, native_family):
        r = tf.resolve_tool_format("json", tf.TOOL_FORMAT_QWEN3_CODER_XML, model=CODER_MODEL)
        assert (r.name, r.source) == ("json", "override")

    def test_families_are_read_from_the_name(self):
        assert tf.native_family("Qwen3.5-9B-The-Defiant-Fable-MTP-Q6_K") == "qwen3.5"
        assert tf.native_family("Nanbeige4.2-3B-Q4_K_M") == "nanbeige"
        assert tf.native_family(CODER_MODEL) == "qwen3-coder"
        assert tf.native_family("Qwen2.5-Coder-7B-Instruct") is None


class TestSessionFormat:
    def test_a_passed_family_turns_the_session_native_and_rebuilds_the_prompt(
            self, tmp_path, native_family):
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

    def test_without_the_gate_the_session_stays_json_and_the_prompt_untouched(self, tmp_path):
        agent = _make_agent(tmp_path)
        before = agent._system_prompt
        agent._refresh_tool_format()
        assert agent.tool_format is J and agent._system_prompt == before

    def test_a_backend_without_signals_runs_json(self, tmp_path, native_family):
        agent = _make_agent(tmp_path, signals=None)
        agent._refresh_tool_format()
        assert agent.tool_format is J

    def test_a_model_switch_to_a_json_model_switches_back(self, tmp_path, native_family):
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

    def test_the_lazy_grammar_and_triggers_are_the_format_s(self, tmp_path, native_family):
        pair = self._agent(tmp_path, False)._tool_call_grammar()
        assert pair is not None
        grammar, triggers = pair
        assert grammar == gbnf.TOOL_CALLS_QWEN_XML
        assert triggers[0] == gbnf.TOOL_CALL_TRIGGER and len(triggers) == 2
        assert "write_file" in triggers[1]

    def test_a_reasoning_template_arms_only_the_wrapper_trigger(self, tmp_path, native_family):
        pair = self._agent(tmp_path, True)._tool_call_grammar()
        assert pair is not None
        assert pair[1] == [gbnf.TOOL_CALL_TRIGGER]

    def test_the_forced_grammar_is_native_and_the_reply_is_read_strictly(
            self, tmp_path, native_family):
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

    def test_a_cut_native_call_never_runs_and_is_unfinished(self):
        whole = _write('x = "</tool_call>"\n' + _json_call("run_shell", command="rm x")
                       + "rest of the file\n" * 3)
        for cut in (whole[:len(whole) - 30], whole[:len(whole) - 80]):
            assert parse_tool_calls(cut, NAMES) == []
            assert unfinished_call(cut, NAMES) == "write_file"

    def test_a_bare_native_call_of_a_tool_is_read_and_an_unknown_name_is_not(self):
        bare = "<function=read_file>\n<parameter=path>\nx.py\n</parameter>\n</function>"
        assert [(c.name, c.args) for c in parse_tool_calls(bare, NAMES)] == [
            ("read_file", {"path": "x.py"})]
        assert parse_tool_calls(bare.replace("read_file", "nope"), NAMES) == []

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
            self, tmp_path, native_family):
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

    def test_no_call_is_read_two_ways(self):
        parsed = tf.parse_native_calls(self._REPLY, NAMES)
        assert [c.alternative for c in parsed.calls] == [None, None]
        assert not any(c.ambiguous for c in parsed.calls)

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
        _run(agent, "edit both", [self._edits(), "Done."])
        assert (tmp_path / "a.py").read_text() == "a = 2\n"
        assert (tmp_path / "b.py").read_text() == "b = 2\n"
        assert any("[edit group] Your 2 edit_file calls were applied" in s
                   for s in _sent(agent))
        agent.undo()
        assert (tmp_path / "a.py").read_text() == "a = 1\n"
        assert (tmp_path / "b.py").read_text() == "b = 1\n"
        assert agent.undo() is None

    def test_one_failing_edit_leaves_every_file_unchanged(self, tmp_path):
        self._files(tmp_path)
        agent = _make_agent(tmp_path, signals=None)
        _run(agent, "edit both", [self._edits(b_old="not in the file"), "Done."])
        assert (tmp_path / "a.py").read_text() == "a = 1\n"
        assert (tmp_path / "b.py").read_text() == "b = 1\n"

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
