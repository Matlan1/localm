# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model whose own tool-call syntax localm does not read runs the json format,
and a call it opens with its own marker is held to a json call: the marker is
read from the model's template and its special tokens, and becomes a trigger of
the json call grammar."""

from __future__ import annotations

import re
import struct
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.inference import gbnf
from localm.inference import tool_formats as tf
from localm.model_manager import capabilities as caps
from localm.model_manager import gguf as _gguf

# The parts of Gemma 4's chat template that write a call and a result.
GEMMA_TEMPLATE = (
    "{{ bos_token }}{%- if tools -%}{{- '<|turn>system\\n' -}}"
    "{%- for tool in tools %}{{- '<|tool>' -}}{{- tool | tojson -}}{{- '<tool|>' -}}"
    "{%- endfor -%}{%- endif -%}"
    "{%- for tool_call in message['tool_calls'] -%}"
    "{{- '<|tool_call>call:' + tool_call['function']['name'] + '{' -}}"
    "{{- '}<tool_call|>' -}}{%- endfor -%}"
    "{{- '<|tool_response>response:' -}}{{- '<tool_response|>' -}}"
    "{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- endif -%}")
GEMMA_SPECIALS = frozenset({"<|tool_call>", "<tool_call|>", "<|tool_response>",
                            "<tool_response|>", "<|tool>", "<tool|>", "<|turn>",
                            "<turn|>", "<|channel>", "<channel|>"})
DEEPSEEK_TEMPLATE = (
    "{{'<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['function']['name']"
    " + '<｜tool▁sep｜>' + tool['function']['arguments'] + '<｜tool▁call▁end｜>'}}"
    "{{'<｜tool▁calls▁end｜>'}}{{'<｜tool▁outputs▁begin｜>'}}")
DEEPSEEK_SPECIALS = frozenset({"<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>",
                               "<｜tool▁sep｜>", "<｜tool▁call▁end｜>",
                               "<｜tool▁calls▁end｜>", "<｜tool▁outputs▁begin｜>"})
QWEN_TEMPLATE = ("{{- '<tool_call>\\n{\"name\": \"' + tool_call.name + '\"}\\n</tool_call>' }}"
                 "{{- '<tool_response>\\n' }}")


#  The markers a template and its special tokens name

class TestCallMarkersFromTheTemplate:
    def test_gemma_s_own_call_opening_and_closing_are_read(self):
        assert caps.chat_template_call_markers(GEMMA_TEMPLATE, GEMMA_SPECIALS) == (
            ("<|tool_call>",), ("<tool_call|>",))

    def test_a_begin_and_end_pair_is_read(self):
        openers, closers = caps.chat_template_call_markers(DEEPSEEK_TEMPLATE,
                                                           DEEPSEEK_SPECIALS)
        assert set(openers) == {"<｜tool▁call▁begin｜>", "<｜tool▁calls▁begin｜>"}
        assert set(closers) == {"<｜tool▁call▁end｜>", "<｜tool▁calls▁end｜>"}
        assert list(openers) == sorted(openers) and list(closers) == sorted(closers)

    def test_localm_s_own_opening_is_never_reported(self):
        assert caps.chat_template_call_markers(
            QWEN_TEMPLATE, frozenset({"<tool_call>", "</tool_call>", "<tool_response>"})) == (
            (), ())

    @pytest.mark.parametrize("token", ["<tool_call|>", "</tool_call>", "<|tool_call_end|>",
                                       "<|tool_response>", "[/TOOL_CALLS]",
                                       "<|tool_call_argument_begin|>", "<｜tool▁sep｜>"])
    def test_a_closing_result_or_argument_marker_is_no_opening(self, token):
        assert caps.chat_template_call_markers("x " + token + " y", {token}) == ((), ())

    def test_a_special_token_the_template_never_writes_is_left_out(self):
        assert caps.chat_template_call_markers("{{ messages }}", GEMMA_SPECIALS) == ((), ())

    @pytest.mark.parametrize("template,specials", [(None, GEMMA_SPECIALS), ("", GEMMA_SPECIALS),
                                                   (GEMMA_TEMPLATE, None),
                                                   (GEMMA_TEMPLATE, frozenset())])
    def test_a_missing_input_names_nothing(self, template, specials):
        assert caps.chat_template_call_markers(template, specials) == ((), ())

    def test_the_answer_does_not_depend_on_the_order_of_the_tokens(self):
        a = caps.chat_template_call_markers(DEEPSEEK_TEMPLATE, sorted(DEEPSEEK_SPECIALS))
        b = caps.chat_template_call_markers(DEEPSEEK_TEMPLATE,
                                            sorted(DEEPSEEK_SPECIALS, reverse=True))
        assert a == b


#  The special tokens of a GGUF file

def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gemma_like_gguf(tokens: list[tuple[str, int]], template: str = GEMMA_TEMPLATE,
                     types_first: bool = False) -> bytes:
    texts = [t for t, _ in tokens]
    kinds = [k for _, k in tokens]
    tok_kv = (_s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(texts))
              + b"".join(_s(t) for t in texts))
    typ_kv = (_s("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(kinds))
              + struct.pack(f"<{len(kinds)}i", *kinds))
    kvs = [_s("general.architecture") + struct.pack("<I", 8) + _s("gemma4"),
           _s("tokenizer.chat_template") + struct.pack("<I", 8) + _s(template),
           *((typ_kv, tok_kv) if types_first else (tok_kv, typ_kv))]
    buf = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
    return buf + b"\x00" * max(0, _gguf._GGUF_MIN_BYTES - len(buf))


_TOKENS = [("a", 1), ("tool_call", 1), ("<|tool_call>", 3), ("<tool_call|>", 3),
           ("<|tool_response>", 3), ("<|turn>", 3), ("<unused_tool_call>", 4),
           ("tool_call_word", 1)]


class TestGgufSpecialTokens:
    def _write(self, tmp_path: Path, data: bytes) -> Path:
        p = tmp_path / "m.gguf"
        p.write_bytes(data)
        return p

    @pytest.mark.parametrize("types_first", [False, True])
    def test_only_control_and_user_defined_tokens_are_read(self, tmp_path, types_first):
        p = self._write(tmp_path, _gemma_like_gguf(_TOKENS, types_first=types_first))
        got = _gguf.gguf_special_tokens(p, lambda t: "tool" in t)
        assert got == frozenset({"<|tool_call>", "<tool_call|>", "<|tool_response>",
                                 "<unused_tool_call>"})

    def test_an_unreadable_vocabulary_answers_none(self, tmp_path):
        assert _gguf.gguf_special_tokens(tmp_path / "missing.gguf", bool) is None
        p = self._write(tmp_path, b"NOPE" + b"\x00" * 64)
        assert _gguf.gguf_special_tokens(p, bool) is None
        cut = _gemma_like_gguf(_TOKENS)
        p = self._write(tmp_path, cut[:cut.index(b"<tool_call|>")])
        assert _gguf.gguf_special_tokens(p, bool) is None

    def test_a_gguf_model_s_markers_come_from_its_template_and_vocabulary(self, tmp_path):
        p = self._write(tmp_path, _gemma_like_gguf(_TOKENS))
        caps._call_markers.clear()
        assert caps.path_call_markers(p) == (("<|tool_call>",), ("<tool_call|>",))

    def test_a_model_whose_vocabulary_has_no_call_token_names_none(self, tmp_path):
        p = self._write(tmp_path, _gemma_like_gguf([("a", 1), ("<|turn>", 3)]))
        caps._call_markers.clear()
        assert caps.path_call_markers(p) == ((), ())

    def test_a_huggingface_folder_reads_its_tokenizer_config(self, tmp_path):
        import json
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({
            "chat_template": GEMMA_TEMPLATE,
            "added_tokens_decoder": {
                "1": {"content": "<|tool_call>", "special": True},
                "2": {"content": "<tool_call|>", "special": True},
                "3": {"content": "<|tool_response>", "special": False}}}),
            encoding="utf-8")
        assert caps.path_call_markers(tmp_path) == (("<|tool_call>",), ("<tool_call|>",))


#  The held json format

HELD = tf.JSON.holding(("<|tool_call>",), ("<tool_call|>",))


class TestHeldFormat:
    def test_no_opening_keeps_the_plain_json_format(self):
        assert tf.JSON.holding(()) is tf.JSON
        assert tf.JSON.lazy_grammar() == gbnf.TOOL_CALLS_ONLY
        assert tf.JSON.triggers() == [gbnf.TOOL_CALL_TRIGGER]

    def test_the_model_s_own_opening_also_triggers_the_call_grammar(self):
        triggers = HELD.triggers()
        assert triggers[0] == gbnf.TOOL_CALL_TRIGGER
        assert len(triggers) == 2
        m = re.search(triggers[1], 'I will patch it. <|tool_call>{"name": "x"}')
        assert m is not None and m.group(1).startswith("<|tool_call>")
        assert re.search(triggers[1], "<tool_call>") is None

    def test_the_held_grammar_is_well_formed(self):
        for fmt in (HELD, tf.JSON.holding(("[TOOL_CALLS]",), ()),
                    tf.JSON.holding(("<｜tool▁call▁begin｜>",), ("<｜tool▁call▁end｜>",))):
            grammar = fmt.lazy_grammar()
            gbnf.check_grammar_structure(grammar)
            assert grammar.startswith("root ")
            assert "tool-block" in grammar

    def test_an_opening_the_coder_does_not_read_wraps_a_whole_block(self):
        grammar = tf.JSON.holding(("[TOOL_CALLS]",), ()).lazy_grammar()
        assert 'own-wrapped ::= ("[TOOL_CALLS]") opt-ws tool-block' in grammar
        assert "own-block" not in grammar

    def test_the_gemma_prompt_teaches_only_the_json_call(self):
        block = tf.JSON.prompt_block("gemma")
        assert "<|tool_call>" not in block and "call:" not in block
        assert block == tf.JSON.prompt_block("default")

    def test_the_held_call_is_read_as_a_call(self):
        from localm.plugins.coder.parser import parse_tool_calls
        text = ('Patching now.\n<|tool_call>{"name": "patch_file", "args": {"path": "a.py", '
                '"diff": "--- a/a.py\\n+++ b/a.py\\n"}}<tool_call|>')
        calls = parse_tool_calls(text, {"patch_file"})
        assert [(c.name, c.args) for c in calls] == [
            ("patch_file", {"path": "a.py", "diff": "--- a/a.py\n+++ b/a.py\n"})]
        assert not calls[0].lenient


#  The session wiring

def _agent(tmp_path: Path, markers, signals=("json", True, "gemma4e4b")):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = signals[2]
    backend.native_tools = False
    backend.tool_format_signals.return_value = signals
    if markers is None:
        del backend.tool_call_markers
    else:
        backend.tool_call_markers.return_value = markers
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, auto_approve=True)


class TestSessionHoldsTheModelsOwnOpening:
    def test_a_json_session_holds_the_opening_the_backend_reports(self, tmp_path):
        agent = _agent(tmp_path, (("<|tool_call>",), ("<tool_call|>",)))
        agent._refresh_tool_format()
        assert agent.tool_format.name == "json"
        assert agent.tool_format.own_openers == ("<|tool_call>",)
        lazy, triggers = agent._lazy_tool_grammar()[:2] if hasattr(
            agent, "_lazy_tool_grammar") else (None, None)
        del lazy, triggers
        agent._audit.notice.assert_any_call(
            "tool_format", "tool-call format json for gemma4e4b (source: template; a call "
                           "the model opens with its own <|tool_call> is held to json)")

    @pytest.mark.parametrize("markers", [None, ((), ()), "garbage", (("",), ())])
    def test_no_reported_opening_keeps_today_s_behaviour_and_says_so(self, tmp_path,
                                                                    markers):
        agent = _agent(tmp_path, markers)
        agent._refresh_tool_format()
        assert agent.tool_format is tf.JSON
        agent._audit.notice.assert_any_call(
            "tool_format", "tool-call format json for gemma4e4b (source: template; the "
                           "model's template names no call opening of its own, so only "
                           "<tool_call> starts the call grammar)")

    def test_a_native_format_session_holds_nothing(self, tmp_path):
        agent = _agent(tmp_path, (("<|tool_call>",), ()),
                       signals=("qwen3_coder_xml", False, "Qwen3-Coder-30B"))
        agent._refresh_tool_format()
        assert agent.tool_format.name == "qwen3_coder_xml"
        agent.backend.tool_call_markers.assert_not_called()

    def test_a_new_opening_for_the_same_format_refreshes_the_session(self, tmp_path):
        agent = _agent(tmp_path, ((), ()))
        agent._refresh_tool_format()
        agent.backend.tool_call_markers.return_value = (("<|tool_call>",), ())
        assert agent._refresh_tool_format() is True
        assert agent.tool_format.own_openers == ("<|tool_call>",)


class TestHttpBackendMarkers:
    def _backend(self, model="gemma4e4b"):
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

    def test_the_server_s_markers_for_this_model_are_kept(self):
        b = self._backend()
        body = {"effective_ctx_model": "gemma4e4b", "tool_format": "json",
                "chat_template_reasoning": True,
                "tool_call_markers": {"openers": ["<|tool_call>"], "closers": ["<tool_call|>"]}}
        with patch.object(type(b), "_get", return_value=self._resp(body)) as get:
            assert b.tool_call_markers() == (("<|tool_call>",), ("<tool_call|>",))
            assert b.tool_call_markers() == (("<|tool_call>",), ("<tool_call|>",))
        assert get.call_count == 1

    @pytest.mark.parametrize("value", [None, [], {"openers": "x"}, {"openers": [1, ""]}])
    def test_a_malformed_answer_holds_nothing(self, value):
        b = self._backend()
        body = {"effective_ctx_model": "gemma4e4b", "tool_format": "json",
                "tool_call_markers": value}
        with patch.object(type(b), "_get", return_value=self._resp(body)):
            assert b.tool_call_markers() == ((), ())

    def test_a_third_party_server_reports_none(self):
        b = self._backend()
        b._local_server = False
        assert b.tool_call_markers() == ((), ())

    def test_a_failed_read_after_a_good_one_reports_none(self):
        """A backend that names no model runs whatever the server loaded, so a
        later read that fails knows nothing of the model in use."""
        b = self._backend(model="localm")
        body = {"effective_ctx_model": "gemma4e4b", "tool_format": "json",
                "tool_call_markers": {"openers": ["<|tool_call>"], "closers": []}}
        with patch.object(type(b), "_get", return_value=self._resp(body)):
            assert b.tool_call_markers() == (("<|tool_call>",), ())
        with patch.object(type(b), "_get", side_effect=OSError("server gone")):
            assert b.tool_call_markers() == ((), ())


class TestConfigRoute:
    def test_the_loaded_model_s_markers_are_reported(self, tmp_path):
        from localm.inference.routes.config import _engine_call_markers
        p = tmp_path / "m.gguf"
        p.write_bytes(_gemma_like_gguf(_TOKENS))
        caps._call_markers.clear()
        engine = MagicMock()
        engine.model_path = str(p)
        assert _engine_call_markers(engine) == {"openers": ["<|tool_call>"],
                                                "closers": ["<tool_call|>"]}

    @pytest.mark.parametrize("engine", [None, MagicMock(model_path=None),
                                        MagicMock(model_path="")])
    def test_no_loaded_model_reports_none(self, engine):
        from localm.inference.routes.config import _engine_call_markers
        assert _engine_call_markers(engine) == {"openers": [], "closers": []}


#  A held call opened inside a think block reaches the content

_CALL = '<|tool_call>{"name": "read_file", "args": {"path": "a.py"}}<tool_call|>'
_THOUGHT = "<think>I need the file first. " + _CALL


class TestTheHeldOpeningEndsTheReasoning:
    def test_the_exit_markers_name_the_model_s_own_opening(self):
        assert gbnf.think_exit_marker(True, HELD.triggers()) == (
            "<tool_call>", "<|tool_call>")
        assert gbnf.think_exit_marker(True, tf.JSON.triggers()) == "<tool_call>"
        assert gbnf.think_exit_marker(False, HELD.triggers()) is None

    @pytest.mark.parametrize("fmt,marker", [
        (tf.KIMI_K2, None), (tf.HARMONY, None), (tf.LLAMA3_JSON, None),
        (tf.QWEN3_CODER_XML, "<tool_call>"), (tf.GEMMA4, "<|tool_call>")])
    def test_other_formats_keep_their_exit(self, fmt, marker):
        assert gbnf.think_exit_marker(True, fmt.triggers(["read_file"])) == marker

    def test_split_think_gives_the_call_as_content(self):
        from localm.textnorm import split_think
        em = gbnf.think_exit_marker(True, HELD.triggers())
        assert split_think(_THOUGHT, em) == (_CALL, "I need the file first. ")
        assert split_think("<think>plan</think>" + _CALL, em) == (_CALL, "plan")

    def test_the_stream_splits_it_the_same_however_it_is_cut(self):
        import random

        from localm.textnorm import ThinkSplitter, split_think
        em = gbnf.think_exit_marker(True, HELD.triggers())
        for text in (_THOUGHT, "<think>a <|tool <tool_call|> b</think>c", _THOUGHT[:-3]):
            want = split_think(text, em)
            rng = random.Random(3)
            for _ in range(200):
                cuts = sorted(rng.sample(range(1, len(text)), rng.randint(1, 10)))
                splitter = ThinkSplitter(exit_marker=em)
                content, reasoning = [], []
                for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True):
                    c, r = splitter.feed(text[a:b])
                    content.append(c)
                    reasoning.append(r)
                c, r = splitter.flush()
                content.append(c)
                reasoning.append(r)
                assert ("".join(content), "".join(reasoning)) == want, (text, cuts)
