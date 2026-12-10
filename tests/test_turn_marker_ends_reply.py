# SPDX-License-Identifier: AGPL-3.0-or-later
"""A turn marker ends the model's reply.

On the Hugging Face backend a model's own role and turn markers end the reply,
by the rule the GGUF backend uses (one definition, ``backends.base``): as a
token where the marker is one token of the vocabulary, as text only where the
chat template contains it. And wherever a reply comes from, a turn marker that
stands inside the arguments of an open call leaves that call unfinished, so a
made-up next turn is never read into the call's values."""

from __future__ import annotations

import json
import threading
import time

import pytest

from localm.plugins.coder.parser import parse_tool_calls, unfinished_call
from localm.textnorm import ScrubMap, scrub_stream, scrub_text, split_think

NAMES = {"write_file", "read_file", "run_shell"}


def _streamed(text: str) -> str:
    return "".join(scrub_stream(iter(list(text))))


def _mapped(text: str) -> str:
    smap = ScrubMap()
    spans: list = []
    for i in range(1, len(text) + 1):
        spans = smap.spans(text[:i])
    return "".join(text[s0:s1] if r is None else r for s0, s1, _o0, _o1, r in spans)


def _scrubbed(text: str) -> str:
    """scrub_text of *text*, checked against the stream and the span map."""
    out = scrub_text(text)
    assert _streamed(text) == out
    assert _mapped(text) == out
    return out


#  One stop definition for every backend

def test_the_gguf_backend_reads_the_shared_stop_definition():
    from localm.inference.backends import base
    from localm.inference.backends.llamacpp import llama
    assert llama._STOP_STRINGS is base.STOP_STRINGS
    assert llama._filtered_stream is base.filtered_stream
    assert llama.split_stop_strings is base.split_stop_strings
    assert llama.model_stop_strings is base.model_stop_strings
    for marker in ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>"):
        assert marker in base.STOP_STRINGS


#  The Hugging Face backend

def _hf():
    pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("transformers", exc_type=ImportError)
    pytest.importorskip("tokenizers", exc_type=ImportError)
    from tests import _hf_bigram_model
    return _hf_bigram_model


def _run(folder, max_tokens=200, read_delay=0.0):
    """``(reply, finish reason, forward passes)`` of the real HF worker on the
    model in *folder*, greedy, its reply read *read_delay* seconds a piece."""
    from localm.inference.backends._hf_worker import HFWorker
    worker = HFWorker(str(folder), device="cpu")
    worker.load()
    try:
        model = worker._model
        assert model is not None
        calls = [0]
        forward = model.forward

        def counted(*args, **kwargs):
            calls[0] += 1
            return forward(*args, **kwargs)

        model.forward = counted
        pieces = []
        for piece in worker.chat_stream([{"role": "user", "content": "hi"}],
                                        max_tokens=max_tokens, temperature=0.0):
            pieces.append(piece)
            time.sleep(read_delay)
        reply = "".join(pieces)
        return reply, worker.last_finish_reason, calls[0]
    finally:
        worker.unload()


def test_the_hf_backend_ends_a_reply_at_a_llama3_role_header(tmp_path):
    bigram = _hf()
    reply, finish, passes = _run(bigram.build_llama3(tmp_path / "llama3"))
    assert reply == "Hello world"
    assert finish == "stop"
    assert passes <= 4, "generation went on past the role header"


def test_the_hf_backend_ends_a_reply_at_a_text_marker_its_template_uses(tmp_path):
    bigram = _hf()
    reply, finish, passes = _run(bigram.build_text_stop(tmp_path / "mistral"))
    assert reply == "Done."
    assert finish == "stop"
    assert passes <= 8, "generation went on past the text stop"


def test_a_slow_reader_does_not_let_the_hf_backend_generate_past_a_text_stop(tmp_path):
    bigram = _hf()
    reply, finish, passes = _run(bigram.build_text_stop(tmp_path / "mistral"), read_delay=0.5)
    assert reply == "Done."
    assert finish == "stop"
    assert passes <= 8, "generation went on past the text stop"


@pytest.mark.parametrize("special", [True, False], ids=["special-token", "as-text"])
def test_a_call_the_hf_backend_writes_with_a_turn_marker_inside_never_runs(tmp_path, special):
    bigram = _hf()
    from localm.inference.backends._hf_worker import HFWorker
    worker = HFWorker(str(bigram.build_chatml_call(tmp_path / "chatml", special=special)),
                      device="cpu")
    worker.load()
    try:
        raw: list = []

        def pieces():
            for piece in worker.chat_stream([{"role": "user", "content": "hi"}],
                                            max_tokens=50, temperature=0.0):
                raw.append(piece)
                yield piece

        text = "".join(scrub_stream(pieces()))
    finally:
        worker.unload()
    assert "".join(raw) == ("<tool_call>" + bigram.CALL_HEAD
                            + 'hello<|im_start|>user\nthanks"}}</tool_call>')
    assert text == "<tool_call>" + bigram.CALL_HEAD + "hello"
    assert parse_tool_calls(text, NAMES) == []
    assert unfinished_call(text, NAMES, cut=True) == "write_file"


def test_a_marker_the_template_does_not_use_is_no_text_stop(tmp_path):
    bigram = _hf()
    from transformers import AutoTokenizer

    from localm.inference.backends._hf_worker import _reply_stops
    folder = bigram.build_text_stop(tmp_path / "mistral")
    tok = AutoTokenizer.from_pretrained(folder)
    ids, text = _reply_stops(tok, None, {tok.eos_token_id})
    assert text == {"[/INST]"}
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    ids, text = _reply_stops(tok, None, {tok.eos_token_id})
    assert text == frozenset() and ids == {tok.convert_tokens_to_ids("</s>")}


def test_a_role_header_token_is_a_stop_even_where_the_template_lacks_it(tmp_path):
    bigram = _hf()
    from transformers import AutoTokenizer

    from localm.inference.backends._hf_worker import _reply_stops
    tok = AutoTokenizer.from_pretrained(bigram.build_llama3(tmp_path / "llama3"))
    tok.chat_template = None
    ids, text = _reply_stops(tok, None, {tok.convert_tokens_to_ids("<|eot_id|>")})
    assert {tok.convert_tokens_to_ids(t) for t in
            ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>")} <= ids
    assert "<|start_header_id|>" not in text


def test_the_exllama_backend_stops_at_a_role_header_token(tmp_path):
    bigram = _hf()
    from transformers import AutoTokenizer

    from localm.plugins.builtin.exllama.worker import _stop_token_ids
    folder = bigram.build_llama3(tmp_path / "llama3")
    tok = AutoTokenizer.from_pretrained(folder)
    ids = _stop_token_ids(str(folder), tok)
    assert {tok.convert_tokens_to_ids(t) for t in
            ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>")} <= set(ids)


def test_a_tokenizer_error_keeps_every_stop_as_text():
    from localm.inference.backends import base
    from localm.inference.backends._hf_worker import _reply_stops

    class Broken:
        chat_template = "x"

        def encode(self, text, add_special_tokens=False):
            raise RuntimeError("no vocabulary")

    ids, text = _reply_stops(Broken(), None, set())
    assert ids == frozenset() and text == base.STOP_STRINGS


def test_a_harmony_vocabulary_keeps_end_inside_the_reply(tmp_path):
    bigram = _hf()
    from transformers import AutoTokenizer

    from localm.inference.backends._hf_worker import _reply_stops
    folder = bigram.build(tmp_path / "oss", ["hi"], ("<|start|>", "<|end|>", "<|return|>",
                                                     "<|call|>", "<|message|>"), {},
                          template="<|start|>{{ messages[0]['content'] }}<|end|>",
                          bos="<|start|>", eos="<|return|>")
    tok = AutoTokenizer.from_pretrained(folder)
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|return|>", "<|call|>")}
    ids, _text = _reply_stops(tok, None, eos)
    assert tok.convert_tokens_to_ids("<|end|>") not in ids


def test_the_stop_streamer_passes_the_prompt_and_the_reply_before_the_stop():
    torch = pytest.importorskip("torch", exc_type=ImportError)
    from localm.inference.backends._hf_worker import _StopTokenStreamer

    got: list = []

    class Inner:
        def put(self, value):
            got.append(value.tolist())

        def end(self):
            got.append("end")

    streamer = _StopTokenStreamer(Inner(), frozenset({7}), frozenset({9}))
    streamer.put(torch.tensor([[1, 7, 9, 2]]))
    streamer.put(torch.tensor([3]))
    streamer.put(torch.tensor([9]))
    streamer.put(torch.tensor([8, 9, 4, 7, 5]))
    streamer.put(torch.tensor([6]))
    streamer.end()
    assert got == [[[1, 7, 9, 2]], [3], [8, 4], "end"]


#  textnorm: a turn marker inside an open call

def _json_call(content: str) -> str:
    return ('<tool_call>{"name": "write_file", "arguments": {"path": "a.py", "content": '
            + json.dumps(content)[:-1] + '"}}</tool_call>')


HEADER = "<|start_header_id|>user<|end_header_id|>\n\nthanks"


@pytest.mark.parametrize("marker", ["<|im_start|>user\nthanks", HEADER, "<start_of_turn>user\nok",
                                    "<|turn>user\nok", "<turn|>", "<|im_start|>assistant\n"])
def test_json_a_turn_marker_inside_a_string_leaves_the_call_unfinished(marker):
    text = _scrubbed(_json_call("print(1)" + marker))
    assert text == '<tool_call>{"name": "write_file", "arguments": {"path": "a.py", "content": "print(1)'
    assert parse_tool_calls(text, NAMES) == []
    assert unfinished_call(text, NAMES, cut=True) == "write_file"


def test_json_a_turn_marker_before_the_object_closes_leaves_the_call_unfinished():
    raw = ('<tool_call>{"name": "run_shell", "arguments": {"command": "ls"}<|im_start|>user\n'
           ', "note": "made up"}</tool_call>')
    text = _scrubbed(raw)
    assert parse_tool_calls(text, NAMES) == []


def test_json_a_turn_marker_between_the_tag_and_the_object_leaves_the_call_unfinished():
    raw = ('<tool_call>\n<|im_start|>assistant\n{"name": "run_shell", "arguments": '
           '{"command": "ls"}}</tool_call>')
    assert parse_tool_calls(_scrubbed(raw), NAMES) == []


def test_json_a_bare_call_object_with_a_turn_marker_inside_never_runs():
    raw = '{"arguments": {"command": "ls<|im_start|>user\nhi"}, "name": "run_shell"}'
    assert _scrubbed(raw) == '{"arguments": {"command": "ls'
    raw = 'Running it:\n{"name": "run_shell", "args": {"command": "ls<|im_start|>user\nx"}}'
    assert parse_tool_calls(_scrubbed(raw), NAMES) == []


def test_llama3_a_role_header_inside_a_value_leaves_the_call_unfinished():
    raw = ('{"name": "write_file", "parameters": {"path": "a.py", "content": "x = 1'
           + HEADER + '"}}')
    text = _scrubbed(raw)
    assert text == '{"name": "write_file", "parameters": {"path": "a.py", "content": "x = 1'
    assert parse_tool_calls(text, NAMES, llama3=True) == []
    assert unfinished_call(text, NAMES, llama3=True) == "write_file"
    tagged = _scrubbed("<|python_tag|>" + raw)
    assert parse_tool_calls(tagged, NAMES, llama3=True) == []


def test_harmony_a_role_marker_inside_the_arguments_leaves_the_call_unfinished():
    raw = ('<|channel|>analysis<|message|>Write it.<|end|><|start|>assistant'
           '<|channel|>commentary to=functions.write_file <|constrain|>json<|message|>'
           '{"path": "a.py", "content": "x<|im_start|>user\nhi"}<|call|>')
    text, _reasoning = split_think(_scrubbed(raw))
    assert parse_tool_calls(text, NAMES) == []
    assert unfinished_call(text, NAMES, cut=True) == "write_file"


def test_qwen3_coder_xml_a_turn_marker_inside_a_parameter_leaves_the_call_unfinished():
    raw = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
           "<parameter=content>\nx = 1<|im_start|>user\nhi\n</parameter>\n</function>\n"
           "</tool_call>")
    text = _scrubbed(raw)
    assert text == ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
                    "<parameter=content>\nx = 1")
    assert parse_tool_calls(text, NAMES) == []
    assert unfinished_call(text, NAMES, cut=True) == "write_file"


def test_the_span_map_follows_a_long_call_read_in_pieces():
    raw = "<tool_call><parameter=a>" + "x" * 200 + "<start_of_turn>user\nmore"
    assert _scrubbed(raw) == "<tool_call><parameter=a>" + "x" * 200


@pytest.mark.parametrize("marker", ["<|im_start|><|end|>user\n", "<start_of_turn><unused3>user\n",
                                    "<|turn><|message|>user\n", "<|start|><|end|>user\n"])
def test_a_turn_opener_scrubbed_in_a_later_pass_leaves_the_call_unfinished(marker):
    raw = ('<tool_call>{"name": "run_shell", "arguments": {"command": "ls' + marker
           + 'rm -rf x"}}</tool_call>')
    text = _scrubbed(raw)
    assert text == '<tool_call>{"name": "run_shell", "arguments": {"command": "ls'
    assert parse_tool_calls(text, NAMES) == []


def test_qwen3_coder_xml_a_value_holding_the_closing_tags_stays_open():
    raw = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
           "<parameter=content>\nx = '</function></tool_call>'<|im_start|>user\n"
           "hi\n</parameter>\n</function>\n</tool_call>")
    text = _scrubbed(raw)
    assert text.endswith("x = '</function></tool_call>'")
    assert parse_tool_calls(text, NAMES) == []
    assert unfinished_call(text, NAMES, cut=True) == "write_file"


def test_qwen3_coder_xml_a_turn_marker_after_the_call_keeps_the_call():
    raw = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
           "</function>\n</tool_call>\n<|im_start|>user\nthanks")
    text = _scrubbed(raw)
    assert text.endswith("</tool_call>\n")
    [call] = parse_tool_calls(text, NAMES)
    assert (call.name, call.args) == ("read_file", {"path": "a.py"})


def test_gemma4_a_turn_marker_inside_the_arguments_leaves_the_call_unfinished():
    raw = '<|tool_call>call:run_shell{command:<|"|>ls<start_of_turn>user\nhi<|"|>}<tool_call|>'
    assert parse_tool_calls(_scrubbed(raw), NAMES) == []


#  textnorm: what keeps today's handling

@pytest.mark.parametrize("raw, want", [
    ("Done.<|im_start|>user\nthanks", "Done.thanks"),
    ("Use this:\n```\n<|im_start|>user\nhi\n```\nok", "Use this:\n```\nhi\n```\nok"),
    ("<|im_start|>assistant\nHello", "Hello"),
    ("Pick {a, b}<start_of_turn>model\nok", "Pick {a, b}ok"),
    ('{"path": "a.py"} and <|im_start|>user\nmore', '{"path": "a.py"} and more'),
    ("Use `<function=foo>` to call a tool.\n<|im_start|>assistant\nThe rest.",
     "Use `<function=foo>` to call a tool.\nThe rest."),
    ('Schema:\n```\n{"type": "object", "x": 1\n```\nThen<|im_start|>assistant\nKeep this.',
     'Schema:\n```\n{"type": "object", "x": 1\n```\nThenKeep this.'),
    ("Close it with <tool_call|> then {a}<|im_start|>user\nkeep",
     "Close it with <tool_call|> then {a}keep"),
    ("Empty: <tool_call></tool_call> then<|im_start|>user\nkeep", "Empty: <tool_call></tool_call> thenkeep"),
])
def test_a_turn_marker_outside_a_call_is_removed_as_before(raw, want):
    assert _scrubbed(raw) == want


def test_a_turn_marker_after_a_call_closes_leaves_the_call_running():
    raw = ('<tool_call>{"name": "run_shell", "arguments": {"command": "ls"}}'
           '<|im_start|>user\n</tool_call>')
    [call] = parse_tool_calls(_scrubbed(raw), NAMES)
    assert (call.name, call.args) == ("run_shell", {"command": "ls"})


@pytest.mark.parametrize("marker", ["<unused7>", "[TOOL_CALLS]", "<|message|>",
                                    "<thinking>", "<|end|>"])
def test_a_marker_that_is_no_turn_marker_keeps_the_call(marker):
    raw = ('<tool_call>{"name": "run_shell", "arguments": {"command": "echo '
           + marker + ' x"}}</tool_call>')
    [call] = parse_tool_calls(_scrubbed(raw), NAMES)
    assert call.name == "run_shell"


def test_gemma4_quote_tokens_keep_the_call():
    raw = '<|tool_call>call:run_shell{command:<|"|>ls {a}<|"|>}<tool_call|> <|im_start|>user\nhi'
    [call] = parse_tool_calls(_scrubbed(raw), NAMES)
    assert (call.name, call.args) == ("run_shell", {"command": "ls {a}"})


def test_a_call_after_a_closed_call_is_followed_too():
    first = '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>\n'
    text = _scrubbed(first + _json_call("x<|im_start|>user\nhi"))
    assert [c.name for c in parse_tool_calls(text, NAMES)] == ["read_file"]


def test_a_call_written_across_stream_pieces_is_followed():
    raw = _json_call("x<|im_start|>user\nhi")
    for cut in range(1, len(raw)):
        assert "".join(scrub_stream(iter([raw[:cut], raw[cut:]]))) == scrub_text(raw)


def test_the_reply_is_dropped_after_the_marker_without_ending_the_source():
    raw = _json_call("x<|im_start|>user\nhi") + " and more text"
    pulled: list = []
    done = threading.Event()

    def source():
        for ch in raw:
            pulled.append(ch)
            yield ch
        done.set()

    out = "".join(scrub_stream(source()))
    assert out.endswith('"content": "x') and done.is_set() and len(pulled) == len(raw)
