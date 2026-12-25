# SPDX-License-Identifier: AGPL-3.0-or-later
"""A call the reply left unfinished is told apart by why it was left: only a
reply the length limit cut gets the raised limit; one that stopped by itself
(a turn marker inside the call, an end-of-turn token) gets its own note and the
limit stays. The first part of a call head that has not reached the tool's name
(``{"nam``) is a call that was cut off, never the answer."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.inference import tool_formats as tf
from localm.plugins.coder import parser
from localm.plugins.coder.agent.context import _ContextMixin
from tests import test_harmony_tool_format as H
from tests import test_kimi_tool_format as K
from tests.plugins.coder.test_loose_call_format import _replies_were

NAMES = {"write_file", "read_file", "edit_file", "run_shell"}
FRAGMENTS = ['{"nam', '{"', '{"name": "wri', '<function=wri', '{']
SESSIONS = [
    (tf.TOOL_FORMAT_JSON, "stub-model"),
    (tf.TOOL_FORMAT_QWEN3_CODER_XML, "Qwen3-Coder-30B-A3B-Instruct-Q6_K"),
    (tf.TOOL_FORMAT_LLAMA3_JSON, "Llama-3.3-8B-Instruct"),
    (tf.TOOL_FORMAT_KIMI_K2, "Kimi-Linear-48B-A3B-Instruct"),
    (tf.TOOL_FORMAT_HARMONY, "gpt-oss-20b-MXFP4"),
]
_BODY = '{"path": "big.py", "content": "x = 1; y'
_KIMI_CALL = K.CB + "functions.write_file:0" + K.AB
_HARMONY_CALL = "<|channel|>commentary to=functions.write_file <|constrain|>json<|message|>"
KIMI_HEADS = [K.content_of(K.SB + K.CB + "functions.wri"),
              K.content_of(K.SB + K.CB + "functions.write_file:0")]
FRAGMENT_CASES = [(fmt, model, frag) for fmt, model in SESSIONS for frag in FRAGMENTS] + [
    (tf.TOOL_FORMAT_KIMI_K2, "Kimi-Linear-48B-A3B-Instruct", frag) for frag in KIMI_HEADS]
HALF_CALLS = {
    tf.TOOL_FORMAT_JSON: '<tool_call>\n{"name": "write_file", "args": {"path": "big.py", '
                         '"content": "x = 1; y',
    tf.TOOL_FORMAT_QWEN3_CODER_XML: "<tool_call>\n<function=write_file>\n"
                                    "<parameter=path>\nbig.py\n</parameter>\n"
                                    "<parameter=content>\nx = 1; y",
    tf.TOOL_FORMAT_LLAMA3_JSON: '{"name": "write_file", "parameters": {"path": "big.py", '
                                '"content": "x = 1; y',
    tf.TOOL_FORMAT_KIMI_K2: K.content_of(K.SB + _KIMI_CALL + _BODY),
    tf.TOOL_FORMAT_HARMONY: H.content_of(H.ANALYSIS + H.NEXT + _HARMONY_CALL + _BODY),
}


def _agent(tmp_path: Path, fmt: str, model: str, **kwargs):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = model
    backend.native_tools = False
    backend.tool_format_signals.return_value = (fmt, False, model)
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        kwargs.setdefault("auto_approve", True)
        kwargs.setdefault("self_verify", False)
        agent = Agent(backend=backend, cwd=tmp_path, **kwargs)
    agent._refresh_tool_format()
    return agent


def _run(agent, task: str, replies: list) -> str:
    """Run *task*; each reply is text or ``(text, finish reason)``."""
    queue = iter(replies)

    def _call(*_a, **_k):
        item = next(queue, "Done.")
        text, finish = item if isinstance(item, tuple) else (item, "stop")
        agent._reply_finish = finish
        return text

    with patch.object(agent, "_call_llm", side_effect=_call):
        return agent.run_task(task)


def _users(agent) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == "user"]


def _notes(agent, needle: str) -> list[str]:
    return [t for t in _users(agent) if needle in t]


@pytest.mark.parametrize("fmt,model", SESSIONS)
def test_a_reply_cut_by_the_length_limit_still_raises_the_limit(tmp_path, fmt, model):
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(HALF_CALLS[fmt], "length")])
    notes = _notes(agent, "ended in the middle")
    assert len(notes) == 1 and "200 tokens from here on" in notes[0]
    assert agent._reply_limit == 200


@pytest.mark.parametrize("fmt,model", SESSIONS)
def test_a_reply_that_stopped_by_itself_in_a_call_keeps_the_limit(tmp_path, fmt, model):
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(HALF_CALLS[fmt], "stop")])
    notes = _notes(agent, "stopped by itself")
    assert len(notes) == 1
    note = notes[0]
    assert "NOT run" in note and "limit is unchanged" in note
    assert "tokens" not in note and "from here on" not in note
    assert "smaller steps" not in note
    assert agent._reply_limit is None
    assert not _notes(agent, "ended in the middle")


def test_a_turn_marker_inside_a_call_is_the_stopped_by_itself_case(tmp_path):
    from localm.textnorm import scrub_text
    fmt, model = tf.TOOL_FORMAT_JSON, "stub-model"
    written = HALF_CALLS[fmt] + "<|im_end|>\n<|im_start|>user\nthanks"
    assert scrub_text(written) != written
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(scrub_text(written), "stop")])
    assert len(_notes(agent, "stopped by itself")) == 1
    assert agent._reply_limit is None


def test_the_run_ends_saying_the_call_kept_ending_before_it_was_complete(tmp_path):
    fmt, model = tf.TOOL_FORMAT_JSON, "stub-model"
    agent = _agent(tmp_path, fmt, model, max_turns=20)
    _replies_were(agent.backend)
    result = _run(agent, "write big.py", [(HALF_CALLS[fmt], "stop")] * 10)
    assert "kept ending before the call was complete" in result
    assert agent._reply_limit is None


def test_a_runaway_call_keeps_its_own_note_whatever_the_finish_reason(tmp_path):
    fmt, model = tf.TOOL_FORMAT_JSON, "stub-model"
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    sent: list = []

    def _call(*_a, **_k):
        if sent:
            return "Done."
        sent.append(1)
        agent._runaway_reason = "blank run"
        agent._reply_finish = "stop"
        return HALF_CALLS[fmt]

    with patch.object(agent, "_call_llm", side_effect=_call):
        agent.run_task("write big.py")
    assert _notes(agent, "kept repeating") and agent._reply_limit is None
    assert not _notes(agent, "stopped by itself")


# A call head that has not reached the tool's name.

@pytest.mark.parametrize("fmt,model,fragment", FRAGMENT_CASES)
def test_a_call_head_fragment_is_never_the_answer(tmp_path, fmt, model, fragment):
    agent = _agent(tmp_path, fmt, model)
    result = _run(agent, "hello, how are you", [(fragment, "stop"), "Hello, I am fine."])
    assert fragment not in result and "Hello, I am fine." in result
    assert len(_notes(agent, "[tool-call format]")) == 1


@pytest.mark.parametrize("answer, head", [
    ('Done. It writes "index [" instead of "index {"', False), ('Done.\n3. `out << "a [\\n";` - writes "index [" instead of "index {"\n', False),
    ('The text is now {"', True), ('I set "a" to "b".\n{"', True), ('It says "a" and "b". {"', True), ('He said "go.\n{"', True),
    ('It writes "index {"nam', True), ('It writes "index {"name": "wri', True)])
def test_a_brace_before_the_closing_quote_at_the_end_of_an_answer_is_no_call(tmp_path, answer, head):
    assert parser.call_head_fragment(answer) is head
    agent = _agent(tmp_path, *SESSIONS[1])
    result = _run(agent, "hello, how are you", [(answer, "stop"), "Hello, I am fine."])
    assert ("Hello, I am fine." in result) is head and bool(_notes(agent, "[tool-call format]")) is head


@pytest.mark.parametrize("fragment", ['{"nam', '{"name": "wri'])
def test_a_fragment_cut_by_the_limit_raises_it_and_one_that_stopped_does_not(
        tmp_path, fragment):
    cut = _agent(tmp_path, tf.TOOL_FORMAT_LLAMA3_JSON, "Llama-3.3-8B-Instruct")
    _replies_were(cut.backend)
    _run(cut, "hello", [(fragment, "length"), "Hi."])
    assert cut._reply_limit == 200
    stopped = _agent(tmp_path, tf.TOOL_FORMAT_LLAMA3_JSON, "Llama-3.3-8B-Instruct")
    _replies_were(stopped.backend)
    _run(stopped, "hello", [(fragment, "stop"), "Hi."])
    assert stopped._reply_limit is None and _notes(stopped, "stopped by itself")


def test_a_run_that_only_ever_ends_in_a_fragment_does_not_show_it(tmp_path):
    agent = _agent(tmp_path, tf.TOOL_FORMAT_LLAMA3_JSON, "Llama-3.3-8B-Instruct", max_turns=20)
    result = _run(agent, "hello", [('{"nam', "stop")] * 10)
    assert '{"nam' not in result
    assert "kept ending before the call was complete" in result


def test_a_fragment_after_complete_calls_is_not_shown_and_is_told_to_the_model(tmp_path):
    events: list = []
    agent = _agent(tmp_path, tf.TOOL_FORMAT_JSON, "stub-model",
                   on_event=lambda e: events.append(e))
    reply = ("Reading it.\n<tool_call>\n"
             + json.dumps({"name": "read_file", "args": {"path": "a.py"}})
             + "\n</tool_call>\n{\"nam")
    (tmp_path / "a.py").write_text("x = 1\n")
    _run(agent, "read a.py", [(reply, "stop"), "It is x = 1."])
    texts = [e.get("text", "") for e in events if e.get("type") == "assistant_text"]
    assert texts and not any('{"nam' in t for t in texts)
    assert _notes(agent, "stopped by itself")


@pytest.mark.parametrize("answer", [
    "A dict literal starts with {", "Use {x} here", 'Result: {"x": 1',
    "```json\n{\"nam\n```", "Call it like `{\"nam`"])
def test_prose_that_only_looks_a_little_like_a_head_is_still_an_answer(tmp_path, answer):
    agent = _agent(tmp_path, tf.TOOL_FORMAT_JSON, "stub-model")
    result = _run(agent, "explain", [(answer, "stop")])
    assert answer.strip() in result and not _notes(agent, "[tool-call format]")


# The live display.

def _stream(pieces):
    return list(_ContextMixin._stream_hiding_tool_calls(iter(pieces), tool_names=NAMES))


@pytest.mark.parametrize("pieces", [['{"na', 'm'], ['Hi.\n{"name": "wri'], ["{"],
                                    ["<function=wr", "i"]])
def test_the_live_display_hides_a_head_fragment_at_the_end(pieces):
    out = _stream(pieces)
    shown = "".join(p for p, hidden in out if not hidden)
    assert "{" not in shown and "<function" not in shown
    assert "".join(p for p, _h in out) == "".join(pieces)


def test_the_live_display_still_shows_ordinary_braces():
    out = _stream(['It is {x', '} and {"a": 1}'])
    assert all(not hidden for _p, hidden in out)


def test_the_stream_is_a_generator_of_the_same_text_the_loop_reads():
    pieces = itertools.chain(['{"n'], ['ame": "wri'])
    out = _stream(list(pieces))
    assert "".join(p for p, _h in out) == '{"name": "wri'


def test_the_kimi_head_shapes_are_what_the_reader_leaves():
    assert KIMI_HEADS == ["functions.wri", "functions.write_file:0"]


# The run the one-shot surfaces (the MCP tool, the CLI) report: its final text.

def test_a_trailing_fragment_never_reaches_the_final_text_a_one_shot_run_returns(tmp_path):
    from localm.plugins.coder import runner
    from localm.plugins.coder.audit import SessionMode
    from tests.plugins.coder.test_runner import _Scripted
    (tmp_path / "proj").mkdir()
    with patch("localm.plugins.coder.hook_trust.project_trusted", lambda cwd: True), \
         patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        for replies in (['{"nam', "All fine."], ['{"nam']):
            agent = runner.build_agent(
                _Scripted(replies), tmp_path / "proj", task="say hello", max_turns=6,
                auto_approve=True, always_confirm=(), session_mode=SessionMode.LOG)
            try:
                result = runner.run_single_task(agent, "say hello")
            finally:
                runner.finish_agent(agent)
            assert '{"nam' not in result.response
            assert result.as_dict()["response"] == result.response


@pytest.mark.parametrize("window_short, says, not_says", [
    (False, "reply length limit", "context window could not grow"),
    (True, "the context window could not grow to hold it", "reply length limit"),
])
def test_a_call_cut_at_the_end_of_the_context_says_so(tmp_path, window_short, says, not_says):
    fmt, model = tf.TOOL_FORMAT_JSON, "stub-model"
    agent = _agent(tmp_path, fmt, model, max_turns=20)
    _replies_were(agent.backend)
    agent.backend.last_window_short = window_short
    result = _run(agent, "write big.py", [(HALF_CALLS[fmt], "length")] * 10)
    assert "kept ending before the call was complete" in result
    assert says in result and not_says not in result


@pytest.mark.parametrize("window_short", [False, True])
def test_the_note_for_a_cut_call_names_the_window_when_it_could_not_grow(tmp_path, window_short):
    fmt, model = tf.TOOL_FORMAT_JSON, "stub-model"
    agent = _agent(tmp_path, fmt, model, max_turns=20)
    _replies_were(agent.backend)
    agent.backend.last_window_short = window_short
    _run(agent, "write big.py", [(HALF_CALLS[fmt], "length"), "Done."])
    notes = [u for u in _users(agent) if "was NOT run" in u]
    assert notes
    if window_short:
        assert "the context window could not grow to hold it" in notes[0]
        assert "reply limit" not in notes[0] and "tokens long" not in notes[0]
    else:
        assert "context window" not in notes[0]


@pytest.mark.parametrize("window_short", [False, True])
def test_a_cut_answer_names_the_window_when_it_could_not_grow(tmp_path, window_short):
    fmt, model = tf.TOOL_FORMAT_JSON, "stub-model"
    agent = _agent(tmp_path, fmt, model, max_turns=20)
    _replies_were(agent.backend)
    agent.backend.last_window_short = window_short
    result = _run(agent, "explain it", [("A long answer that goes on", "length")] * 10)
    notes = [u for u in _users(agent) if u.startswith("[reply length]")]
    assert notes
    if window_short:
        for note in notes:
            words, condition, advice = note.partition("For such a file: ")
            assert "An answer in words stays here in the reply" in words
            assert condition and "write_file" not in words and "write_file" in advice
        assert all("the context window could not grow to hold it" in n for n in notes)
        assert not any("reply length limit" in n for n in notes)
        assert "[cut off: the context window could not grow" in result
    else:
        assert all("reply length limit" in n for n in notes)
        assert "context window" not in result
